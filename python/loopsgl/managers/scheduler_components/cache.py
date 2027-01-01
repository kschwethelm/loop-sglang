from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from loopsgl.core import Req
from loopsgl.kernel.batch import assign_req_to_token_pool_func
from loopsgl.kvcache import (
    BaseCacheHandle,
    BaseKVCachePool,
    MatchResult,
    create_prefix_cache,
    create_token_to_kv_pool_allocator,
)
from loopsgl.kvcache.advance import retire_window_rows
from loopsgl.kvcache.allocator import BaseTokenToKVPoolAllocator, SWATokenToKVPoolAllocator
from loopsgl.kvcache.hicache_controller import DevicePool, HiCacheController
from loopsgl.kvcache.host_memory import HICACHE_HOST_MEMORY_FRACTION
from loopsgl.kvcache.last_exited import LastExitedKVCache
from loopsgl.kvcache.no_prefix_cache import NoPrefixCache
from loopsgl.kvcache.sconv_pool import RecurrentStatePool, sconv_track_interval
from loopsgl.kvcache.swa_memory_pool import SWAKVPool
from loopsgl.kvcache.unified_cache.components import ComponentType
from loopsgl.kvcache.unified_radix_cache import UnifiedCacheHandle, UnifiedRadixCache
from loopsgl.model_executor.sample import make_device_tensor
from loopsgl.utils import align_down, div_ceil

# As SGLang's default --hicache-ratio.
DEFAULT_HICACHE_RATIO = 2.0


class CacheManager:
    def __init__(
        self,
        num_pages: int,
        page_size: int,
        page_table: torch.Tensor,
        disable_radix_cache: bool = False,
        kv_cache: BaseKVCachePool | None = None,
        prefill_loop_steps: int | None = None,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator | None = None,
        sliding_window_size: int = -1,
        sconv_state_pool: RecurrentStatePool | None = None,
    ) -> None:
        # Page 0 is reserved for padding; the allocator hands out page-aligned locations.
        device = page_table.device
        if token_to_kv_pool_allocator is None:
            token_to_kv_pool_allocator = create_token_to_kv_pool_allocator(
                num_pages * page_size, page_size, device, kv_cache
            )
        if token_to_kv_pool_allocator.size_full != num_pages * page_size:
            raise ValueError("The KV allocator does not match the page count.")
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.swa_allocator: SWATokenToKVPoolAllocator | None = None
        if isinstance(token_to_kv_pool_allocator, SWATokenToKVPoolAllocator):
            if sliding_window_size < 0:
                raise ValueError("Hybrid SWA memory requires a sliding window.")
            self.swa_allocator = token_to_kv_pool_allocator
        self.sconv_state_pool = sconv_state_pool
        self.prefix_cache = create_prefix_cache(
            device=device,
            disable_radix_cache=disable_radix_cache,
            swa_allocator=self.swa_allocator,
            sconv_state_pool=sconv_state_pool,
            sliding_window_size=sliding_window_size,
        )
        self.radix_cache = (
            self.prefix_cache if isinstance(self.prefix_cache, UnifiedRadixCache) else None
        )
        # The radix cache of a model with recurrent states, whose prefixes end at checkpoints.
        self.hybrid_cache = self.radix_cache if sconv_state_pool is not None else None
        self.sconv_track_interval = sconv_track_interval(page_size)
        self.sliding_window_size = sliding_window_size
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size
        self.version_pool = kv_cache if isinstance(kv_cache, LastExitedKVCache) else None
        self.prefill_loop_steps = prefill_loop_steps
        if self.version_pool is not None and prefill_loop_steps is None:
            self.prefill_loop_steps = self.version_pool.loop_steps

    def match_req(self, req: Req, max_len: int | None = None) -> MatchResult:
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.prefix_cache.match_prefix(
            req.fill_ids[: input_len - 1][:max_len], req.extra_key
        )

    @property
    def available_size(self) -> int:
        return self.get_available_size()

    def supports_swa(self) -> bool:
        return self.swa_allocator is not None

    def supports_prefix_sharing(self) -> bool:
        return not isinstance(self.prefix_cache, NoPrefixCache)

    @property
    def swa_available_size(self) -> int:
        """Count SWA tokens that are free or that the prefix cache can give up."""
        assert self.swa_allocator is not None
        cache = self.radix_cache
        evictable = cache.swa.evictable_size if cache is not None and cache.swa is not None else 0
        return self.swa_allocator.swa_available_size() + evictable

    @property
    def window_checkpoint_interval(self) -> int:
        """Tokens that a request keeps behind its window for its latest state checkpoint."""
        return self.sconv_track_interval if self.hybrid_cache is not None else 0

    @property
    def free_size(self) -> int:
        """Count free full-attention token locations, excluding evictable prefixes."""
        return self.token_to_kv_pool_allocator.owner_available_size()

    def _watermark_size(self, watermark: float) -> int:
        """Count reserved physical slots, or tokens for a fixed-layout KV pool."""
        if self.version_pool is not None:
            return int(watermark * (self.version_pool.num_kv_slots - 1))
        return int(watermark * self.num_pages) * self.page_size

    def get_available_size(self, watermark: float = 0.0) -> int:
        """Count full-depth token capacity after reserving physical KV headroom."""
        logical = self.prefix_cache.size_info.evictable_size + self.free_size
        watermark_size = self._watermark_size(watermark)
        if self.version_pool is None:
            return logical - watermark_size
        return min(
            logical,
            (self.version_pool.available_slots - watermark_size)
            // self.version_pool.slots_per_token
            + self.prefix_cache.size_info.evictable_size,
        )

    def get_prefill_available_size(self, reserved_decode: int = 0, watermark: float = 0.0) -> int:
        """Count prompt capacity after reserving full-depth decoding tokens."""
        pool = self.version_pool
        if pool is None or self.prefill_loop_steps == pool.loop_steps:
            return self.get_available_size(watermark) - reserved_decode
        # Unequal depths disable prefix reuse, so every available slot is request-free.
        logical = self.free_size - reserved_decode
        physical = pool.available_slots - self._watermark_size(watermark)
        physical -= reserved_decode * pool.slots_per_token
        prompt_slots = pool.fixed_groups + self.prefill_loop_steps * pool.core_groups
        return min(logical, physical // prompt_slots)

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    def check_capacity(
        self, needed_pages: int, *, num_running_reqs: int = 0, is_prefill: bool = False
    ) -> None:
        free_pages = self.free_size // self.page_size
        evictable_pages = self.prefix_cache.size_info.evictable_size // self.page_size
        available = self.get_prefill_available_size() if is_prefill else self.available_size
        available_pages = available // self.page_size
        if needed_pages > available_pages:
            raise RuntimeError(
                f"KV cache exhausted: requested {needed_pages} pages, "
                f"{available_pages} available ({free_pages} free, {evictable_pages} evictable), "
                f"{self.num_pages} total, {num_running_reqs} running requests."
            )

    def new_pages_required(self, reqs: Iterable[Req]) -> int:
        """Count page growth for the next forward, using the allocation boundaries."""
        return sum(
            max(
                0,
                div_ceil(req.device_len, self.page_size)
                - div_ceil(req.kv.kv_allocated_len, self.page_size),
            )
            for req in reqs
        )

    def check_decode_mem(self, reqs: Iterable[Req]) -> bool:
        """Whether the next decode step fits after reclaiming expired window rows.

        As in SGLang's check_decode_capacity, reclaimable cache is freed before the check,
        so the retraction loop converges on what the decode allocation can take.
        """
        reqs = list(reqs)
        needed = self.new_pages_required(reqs) * self.page_size
        if self.swa_allocator is not None:
            self.evict_to_free_tokens(reqs, needed)
            if needed > self.swa_available_size:
                return False
        return needed <= self.available_size

    def evict_to_free_tokens(self, reqs: Iterable[Req], num_tokens: int) -> None:
        """Retire the expired window rows of decoding requests while the SWA pool lacks num_tokens.

        Unlocked rows of the prefix cache count as available. A request gives up its state
        checkpoints, whose windows would otherwise stay.
        The guard is the decode branch of ScheduleBatch.maybe_evict_swa without its eviction
        interval: a request before its first decode batch may still have its prefill in
        flight, and the host length lags the token in flight.
        """
        allocator = self.swa_allocator
        assert allocator is not None
        if self.swa_available_size >= num_tokens:
            return
        allocator.free_group_begin()
        try:
            # Nodes split in this order, and all tensor-parallel ranks must evict the same ones.
            for req in sorted(reqs, key=lambda req: req.uid):
                if req.decode_batch_idx >= 1:
                    self._release_checkpoints(req)
                    self.retire_window(req, req.total_len - 1)
        finally:
            allocator.free_group_end()

    def evict_parked_prefill_swa(self, pending_reqs: Iterable[Req]) -> None:
        """Retire expired SWA rows on parked chunked prefills when no forward is in flight."""
        allocator = self.swa_allocator
        assert allocator is not None
        allocator.free_group_begin()
        try:
            for req in pending_reqs:
                if req.kv.holds_kv and req.inflight_middle_chunks == 0:
                    self._release_checkpoints(req)
                    self.retire_window(req, req.kv.kv_committed_len)
        finally:
            allocator.free_group_end()

    def retire_window(self, req: Req, pre_len: int, *, eviction_interval: int = 1) -> None:
        """Retire the window rows of a running request behind pre_len.

        The rows of a matched prefix are only unlocked: the prefix cache owns them.
        """
        assert self.swa_allocator is not None
        kv = req.kv
        retain_floor = None
        if kv.sconv_checkpoints:
            retain_floor = kv.sconv_checkpoints[0][0] - self.sliding_window_size
        handle = kv.cache_handle
        if isinstance(handle, UnifiedCacheHandle) and (handle.swa_lock_start < handle.cached_len):
            floor = pre_len - self.sliding_window_size
            floor = floor if retain_floor is None else min(floor, retain_floor)
            start = min(align_down(floor, self.page_size), handle.cached_len)
            if start >= handle.swa_lock_start + eviction_interval or start == handle.cached_len:
                kv.cache_handle = self.prefix_cache.release_window(handle, start)
            if start < handle.cached_len:
                return
        retire_window_rows(
            req,
            pre_len,
            sliding_window_size=self.sliding_window_size,
            page_size=self.page_size,
            req_to_token=self.page_table,
            token_to_kv_pool_allocator=self.swa_allocator,
            eviction_interval=eviction_interval,
            retain_floor=retain_floor,
        )

    def track_state(self, req: Req, seqlen: int, *, replace: bool = False) -> int | None:
        """Return the slot for a state checkpoint after seqlen tokens, or None without any.

        replace reuses the slot of the request's previous checkpoint: every forward that reads or
        writes a slot runs in launch order.
        """
        checkpoints = req.kv.sconv_checkpoints
        slot = checkpoints.pop()[1] if replace and checkpoints else self._alloc_state_slot()
        if slot is not None:
            checkpoints.append((seqlen, slot))
        return slot

    def _alloc_state_slot(self) -> int | None:
        """Take a free slot, or that of the least recently used state in the prefix cache."""
        assert self.hybrid_cache is not None and self.sconv_state_pool is not None
        slot = self.sconv_state_pool.alloc_slot()
        if slot is None:
            evicted = self.hybrid_cache.evict_state()
            if evicted is None:
                return None
            self._free(evicted, full_only=True)
            slot = self.sconv_state_pool.alloc_slot()
            assert slot is not None
        return slot

    def plan_state_restore(self, req: Req, handle: UnifiedCacheHandle) -> None:
        """Let the first prefill of a request copy the states of its prefix, which stay locked
        until then."""
        assert self.hybrid_cache is not None and self.hybrid_cache.mamba is not None
        if handle.cached_len > 0:
            self.hybrid_cache.lock_state(handle)
            req.kv.sconv_restore_slot = self.hybrid_cache.mamba.data(handle.node).value

    def take_state_restore(self, req: Req) -> int | None:
        """Return the slot of a planned copy, which is launched before any reuse of the slot."""
        slot, req.kv.sconv_restore_slot = req.kv.sconv_restore_slot, None
        if slot is not None:
            assert self.hybrid_cache is not None
            assert isinstance(req.kv.cache_handle, UnifiedCacheHandle)
            self.hybrid_cache.lock_state(req.kv.cache_handle, unlock=True)
        return slot

    # ======================= Host cache ========================
    def init_hicache(
        self,
        streams: Sequence[torch.cuda.Stream],
        *,
        available_bytes: int,
        ratio: float | None,
        size_gb: int,
        write_policy: str,
    ) -> int:
        """Add a host cache to the radix cache, and return its size in bytes.

        It holds ratio times the rows of every device pool, or size_gb in the same proportions.
        Without either, the ratio is 2 or what fits in a share of the available bytes.
        """
        assert self.radix_cache is not None and self.version_pool is None
        kv_cache = self.token_to_kv_pool_allocator.get_kvcache()
        pools: Dict[ComponentType, DevicePool] = {ComponentType.FULL: kv_cache}
        if self.swa_allocator is not None:
            assert isinstance(kv_cache, SWAKVPool)
            pools[ComponentType.FULL] = kv_cache.full_kv_pool
            pools[ComponentType.SWA] = kv_cache.swa_kv_pool
        if self.sconv_state_pool is not None:
            pools[ComponentType.MAMBA] = self.sconv_state_pool
        device_bytes = sum(pool.num_host_rows * pool.host_row_bytes for pool in pools.values())
        if size_gb > 0:
            ratio = size_gb * 1e9 / device_bytes
        elif ratio is None:
            fitting = HICACHE_HOST_MEMORY_FRACTION * available_bytes / device_bytes
            ratio = min(DEFAULT_HICACHE_RATIO, fitting)
        if device_bytes * ratio > available_bytes:
            raise ValueError(
                f"Not enough host memory for the hierarchical cache: {device_bytes * ratio / 1e9:.1f}"
                f" GB requested per rank, {available_bytes / 1e9:.1f} GB available. "
                "Reduce --hicache-ratio or --hicache-size."
            )
        controller = HiCacheController(self.device, streams)
        self.radix_cache.init_hicache(controller, pools, ratio, write_policy)
        return int(device_bytes * ratio)

    def load_back(self, handle: UnifiedCacheHandle) -> bool:
        """Copy what the device lacks of a prefix from the host, if it fits without the KV of
        running requests."""
        cache = self.radix_cache
        assert cache is not None
        load = cache.prepare_load_back(handle)
        full_size, swa_size = load.num_full_tokens, load.num_swa_tokens
        rows: Tuple[torch.Tensor, torch.Tensor | None, int | None] | None = None
        try:
            if full_size <= self.available_size and (
                swa_size == 0 or swa_size <= self.swa_available_size
            ):
                rows = self._alloc_load_back(full_size, swa_size, load.needs_state)
        finally:
            cache.finish_load_back(load, *(rows or ()))
        return rows is not None

    def _alloc_load_back(
        self, full_size: int, swa_size: int, needs_state: bool
    ) -> Tuple[torch.Tensor, torch.Tensor | None, int | None] | None:
        state_slot = self._alloc_state_slot() if needs_state else None
        if needs_state and state_slot is None:
            return None
        full_rows = torch.empty(0, dtype=torch.int32, device=self.device)
        if full_size > 0:
            swa_tail_len = 0 if self.swa_allocator is not None else None
            full_rows = self._allocate(full_size // self.page_size, swa_tail_len=swa_tail_len)
        swa_rows = None
        if swa_size > 0:
            assert self.swa_allocator is not None
            self._evict_swa_for(swa_size)
            swa_rows = self.swa_allocator.swa_attn_allocator.alloc(swa_size)
            assert swa_rows is not None
        return full_rows, swa_rows, state_slot

    def _evict_swa_for(self, swa_size: int) -> None:
        """Evict window KV of the prefix cache until swa_size tokens are free, if it can."""
        assert self.radix_cache is not None and self.swa_allocator is not None
        deficit = swa_size - self.swa_allocator.swa_available_size()
        if deficit > 0 and swa_size <= self.swa_available_size:
            self._free(self.radix_cache.evict_swa(deficit), full_only=True)

    def _release_checkpoints(self, req: Req) -> None:
        for _, slot in req.kv.sconv_checkpoints:
            assert self.sconv_state_pool is not None
            self.sconv_state_pool.free_slot(slot)
        req.kv.sconv_checkpoints.clear()

    def _free_req_range(
        self, req: Req, start: int, end: int, *, reclaimed_versions: int = 0
    ) -> None:
        """Free a page-aligned row range, releasing SWA peers only above the window cursor."""
        row = self.page_table[req.kv.req_pool_idx]
        split = start
        if self.swa_allocator is not None:
            split = min(max(start, req.kv.swa_evicted_seqlen), max(start, end))
            # Retired rows already released their SWA peers; only the full side remains.
            self._free(row[start:split], full_only=True)
        self._free(row[split:end], reclaimed_versions=reclaimed_versions)

    def release_req(self, req: Req) -> None:
        """Release request-owned pages and prefix locks without inserting a prefix."""
        handle = req.kv.cache_handle
        assert handle is not None
        allocated_len = req.kv.kv_allocated_len
        self._free_req_range(
            req, handle.cached_len, allocated_len, reclaimed_versions=req.kv.reclaimed_versions
        )
        req.kv.reclaimed_versions = 0
        self._release_checkpoints(req)
        self.take_state_restore(req)
        self.unlock(handle)

    def allocate_paged(
        self, reqs: List[Req], *, num_running_reqs: int = 0, is_prefill: bool = False
    ) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = div_ceil(req.kv.kv_allocated_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.kv.req_pool_idx, first_page, last_page))
        if needed_pages > 0:
            pool = self.version_pool
            depth = self.prefill_loop_steps if is_prefill else None
            physical_slots = None
            if pool is not None and depth is not None:
                physical_slots = needed_pages * (pool.fixed_groups + depth * pool.core_groups)
            allocated = self._allocate(
                needed_pages, num_running_reqs=num_running_reqs, physical_slots=physical_slots
            )
            if pool is not None:
                pool.reserve_versions(allocated, depth)
                if depth is not None and depth < pool.loop_steps:
                    for req in reqs:
                        req.kv.reclaimed_versions += (req.device_len - req.kv.kv_allocated_len) * (
                            pool.loop_steps - depth
                        )
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)
        for req in reqs:
            req.kv.kv_allocated_len = max(
                req.kv.kv_allocated_len, div_ceil(req.device_len, self.page_size) * self.page_size
            )

    def allocate_for_restore(
        self, req: Req, cached_len: int, backup: torch.Tensor | None = None
    ) -> None:
        """Allocate private pages for restored KV; the next decode allocates its own growth."""
        assert req.kv.kv_committed_len == 0 and cached_len < req.device_len
        num_pages = div_ceil(cached_len, self.page_size)
        physical_slots = None
        swa_tail_len = None
        if self.version_pool is not None:
            assert backup is not None
            physical_slots = self.version_pool.restore_slots(backup, cached_len)
        if self.swa_allocator is not None:
            # Restore SWA rows only for the window tail the snapshot kept.
            assert backup is not None
            swa_tail_len = self._restore_swa_tail_len(backup, cached_len)
        allocated = self._allocate(
            num_pages, physical_slots=physical_slots, swa_tail_len=swa_tail_len
        )
        if swa_tail_len is not None:
            req.kv.swa_evicted_seqlen = num_pages * self.page_size - swa_tail_len
        if self.version_pool is not None:
            req.kv.reclaimed_versions = self.version_pool.reserve_restore_versions(
                allocated, backup
            )
        try:
            _write_page_table(
                self.page_table, allocated, [(req.kv.req_pool_idx, 0, num_pages)], self.page_size
            )
        except Exception:
            if self.swa_allocator is not None:
                self.swa_allocator.free_swa_segment(
                    allocated[req.kv.swa_evicted_seqlen :], start_pos=req.kv.swa_evicted_seqlen
                )
                self._free(allocated, full_only=True)
            else:
                self._free(allocated, reclaimed_versions=req.kv.reclaimed_versions)
            req.kv.reclaimed_versions = 0
            req.kv.swa_evicted_seqlen = 0
            raise
        req.kv.kv_committed_len = cached_len
        req.kv.kv_allocated_len = num_pages * self.page_size

    def cache_req(self, req: Req, *, finished: bool, insert_limit: int | None = None) -> None:
        if self.hybrid_cache is not None:
            self._cache_hybrid_req(req, finished=finished)
            return
        # The old handle protects a tree-owned prefix; the request owns the remaining pages.
        # Insert only committed tokens and free duplicate pages already inserted by other requests.
        # Completion also frees the private tail through the page-aligned allocation boundary.
        insert_len = req.kv.kv_committed_len
        if insert_limit is not None:
            insert_len = min(insert_len, insert_limit)
            insert_len = insert_len // self.page_size * self.page_size
        old_handle = req.kv.cache_handle
        assert old_handle is not None
        # The history of a recomputed request can match a prefix beyond the limit, which the tree
        # keeps owning.
        insert_len = max(insert_len, old_handle.cached_len)
        insert_ids = req.get_token_ids()[:insert_len]
        assert len(insert_ids) == insert_len
        page_indices = self.page_table[req.kv.req_pool_idx, :insert_len]
        cached_len, new_handle = self.prefix_cache.insert_prefix(
            insert_ids, page_indices, req.extra_key
        )
        # unlock until all operations on handle is done
        self.unlock(old_handle)
        # this part is already in the prefix cache, free it
        duplicate_indices = page_indices[old_handle.cached_len : cached_len]
        if not finished and cached_len > old_handle.cached_len:
            # Deferred frees must retain the old indices before the page table is remapped.
            # In-flight batches retain their own page-table snapshots.
            self._free(duplicate_indices.clone())
            page_indices[old_handle.cached_len : cached_len].copy_(
                new_handle.get_matched_indices()[old_handle.cached_len : cached_len]
            )
        else:
            self._free(duplicate_indices)
        if finished:  # this tail part should be freed
            self._free_req_range(
                req,
                new_handle.cached_len,
                req.kv.kv_allocated_len,
                reclaimed_versions=req.kv.reclaimed_versions,
            )
            req.kv.reclaimed_versions = 0
        else:  # keep the tail part, update the handle
            req.kv.cache_handle = new_handle
            self.lock(new_handle)

    def _cache_hybrid_req(self, req: Req, *, finished: bool) -> None:
        """Insert the prefix up to each new state checkpoint, where requests can resume.

        A checkpoint is only taken of launched tokens, which the request history already holds.
        """
        assert self.hybrid_cache is not None
        kv = req.kv
        token_ids = req.get_token_ids() if kv.sconv_checkpoints else None
        for insert_len, slot in kv.sconv_checkpoints:
            old_handle = kv.cache_handle
            assert old_handle is not None
            assert old_handle.cached_len < insert_len <= kv.kv_committed_len
            page_indices = self.page_table[kv.req_pool_idx, :insert_len]
            cached_len, new_handle = self.hybrid_cache.insert_prefix(
                token_ids[:insert_len],
                page_indices,
                req.extra_key,
                protected_len=old_handle.cached_len,
                swa_evicted_seqlen=kv.swa_evicted_seqlen,
                state_slot=slot,
            )
            self.unlock(old_handle)
            self.lock(new_handle)
            duplicate_indices = page_indices[old_handle.cached_len : cached_len]
            if len(duplicate_indices) > 0:
                # As in cache_req: the freed indices must not follow the remapped page table.
                self._free(duplicate_indices.clone(), full_only=True)
                duplicate_indices.copy_(
                    new_handle.get_matched_indices()[old_handle.cached_len : cached_len]
                )
            kv.cache_handle = new_handle
            kv.swa_evicted_seqlen = max(kv.swa_evicted_seqlen, insert_len)
        kv.sconv_checkpoints.clear()
        if finished:
            self.release_req(req)

    def clear(self) -> None:
        """Evict all prefixes and return their pages to the pool when no requests own KV."""
        if (
            self.free_size + self.prefix_cache.size_info.evictable_size
            != self.num_pages * self.page_size
        ):
            raise RuntimeError("Cannot clear the KV cache while request pages are in use.")
        self._free(
            self.prefix_cache.evict(self.prefix_cache.size_info.evictable_size),
            full_only=self.hybrid_cache is not None,
        )
        if self.radix_cache is not None:
            self.radix_cache.clear_host()
        self.check_integrity()

    def check_integrity(self) -> None:
        self.prefix_cache.check_integrity()
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        free_pages = self.free_size // self.page_size
        if free_pages + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({free_pages}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.swa_allocator is not None:
            allocator = self.swa_allocator
            cache = self.radix_cache
            cached = cache.swa.size_info.total_size if cache is not None and cache.swa else 0
            if (
                allocator.swa_available_size() + cached != allocator.size_swa
                or int(allocator.full_to_swa_index_mapping[:-1].count_nonzero()) != cached
            ):
                raise RuntimeError(
                    "SWA integrity check failed:"
                    f" {allocator.swa_available_size()} of {allocator.size_swa} SWA tokens free,"
                    f" {cached} in the prefix cache."
                )
        if self.hybrid_cache is not None:
            mamba = self.hybrid_cache.mamba
            assert mamba is not None
            pool = mamba.state_pool
            if len(pool.free_slots) + mamba.size_info.total_size != pool.num_checkpoints:
                raise RuntimeError("Recurrent state accounting failed.")
        if self.version_pool is not None:
            pool = self.version_pool
            expected = pool.num_kv_slots - 1 - cache_pages * pool.slots_per_token
            if pool.available_slots != expected or int(pool._free_count.item()) != expected:
                raise RuntimeError("Shared KV slot accounting failed.")
        allocators = [self.token_to_kv_pool_allocator]
        if self.swa_allocator is not None:
            allocators = [
                self.swa_allocator.full_attn_allocator,
                self.swa_allocator.swa_attn_allocator,
            ]
        for allocator in allocators:
            assert torch.all(allocator.free_pages >= 1), "Padding page cannot be allocated."

    def finalize_last_exited(self, reqs: List[Req], depths: List[int]) -> None:
        """Publish completed decode depths before freed rows can be reused."""
        pool = self.version_pool
        if pool is None:
            return
        if len(reqs) != len(depths) or any(
            depth < 1 or depth > pool.loop_steps for depth in depths
        ):
            raise ValueError("Invalid completed depth metadata.")
        early = [
            (req, depth) for req, depth in zip(reqs, depths, strict=True) if depth < pool.loop_steps
        ]
        if not early:
            return
        metadata_host = torch.tensor(
            [(req.kv.req_pool_idx, req.device_len - 1, depth) for req, depth in early],
            dtype=torch.int64,
            pin_memory=self.device.type == "cuda",
        )
        metadata = metadata_host.to(self.device, non_blocking=True)
        handles = self.page_table[metadata[:, 0], metadata[:, 1]]
        released = sum(pool.loop_steps - depth for _, depth in early)
        pool.alias_versions(handles, metadata[:, 2], released)
        for req, depth in early:
            req.kv.reclaimed_versions += pool.loop_steps - depth

    def restore_fits(self, req: Req, reserved_size: int, watermark: float) -> bool:
        """Check independent logical and physical budgets without token rounding."""
        evictable = self.prefix_cache.size_info.evictable_size
        logical_available = self.free_size + evictable
        logical_needed = div_ceil(req.device_len, self.page_size) * self.page_size
        watermark_size = self._watermark_size(watermark)
        pool = self.version_pool
        if self.swa_allocator is not None:
            if self._restore_swa_needed(req, reserved_size) > self.swa_available_size:
                return False
        if pool is None:
            return logical_needed + reserved_size + watermark_size <= logical_available
        if logical_needed + reserved_size > logical_available:
            return False
        backup = req.kv.retraction_backup
        assert backup is not None
        slots = pool.restore_slots(backup.cpu_tensors, backup.cached_len)
        physical_needed = slots + pool.slots_per_token * (1 + reserved_size) + watermark_size
        physical_available = pool.available_slots + pool.slots_per_token * evictable
        return physical_needed <= physical_available

    def check_restore_capacity(self, req: Req, reserved_size: int, watermark: float) -> None:
        """Reject an unrestorable snapshot when no running request can free space."""
        if self.restore_fits(req, reserved_size, watermark):
            return
        if self.swa_allocator is not None:
            swa_needed = self._restore_swa_needed(req, reserved_size)
            swa_available = self.swa_available_size
            if swa_needed > swa_available:
                raise RuntimeError(
                    f"SWA KV cache exhausted restoring request {req.uid}: "
                    f"{swa_needed} SWA tokens needed, {swa_available} available, "
                    f"{self.swa_allocator.size_swa} total."
                )
        watermark_size = self._watermark_size(watermark)
        pool = self.version_pool
        if pool is None:
            needed_pages = div_ceil(req.device_len + reserved_size + watermark_size, self.page_size)
            self.check_capacity(needed_pages)
            return
        backup = req.kv.retraction_backup
        assert backup is not None
        slots = pool.restore_slots(backup.cpu_tensors, backup.cached_len)
        evictable = self.prefix_cache.size_info.evictable_size
        physical_needed = slots + pool.slots_per_token * (1 + reserved_size) + watermark_size
        physical_available = pool.available_slots + pool.slots_per_token * evictable
        logical_needed = req.device_len + reserved_size
        logical_available = self.free_size + evictable
        raise RuntimeError(
            f"KV cache exhausted restoring request {req.uid}: "
            f"{physical_needed} KV slots needed, {physical_available} available; "
            f"{logical_needed} logical handles needed, {logical_available} available."
        )

    @contextmanager
    def lazy_free_region(self):
        """Batch frees, as SGLang's free_group_begin() and free_group_end() do."""

        def lazy_free_versions(indices: torch.Tensor, released: int) -> None:
            lazy_free_list.append((indices, released))

        lazy_free_list: List[Tuple[torch.Tensor, int]] = []
        self._free_versions = lazy_free_versions
        self.token_to_kv_pool_allocator.free_group_begin()
        try:
            yield
        finally:
            del self._free_versions
            if lazy_free_list:
                assert self.version_pool is not None
                self.version_pool.free_versions(
                    torch.cat([item[0] for item in lazy_free_list]),
                    sum(item[1] for item in lazy_free_list),
                )
            self.token_to_kv_pool_allocator.free_group_end()

    def _free_versions(self, indices: torch.Tensor, released: int) -> None:
        assert self.version_pool is not None
        self.version_pool.free_versions(indices, released)

    def _restore_swa_needed(self, req: Req, reserved_size: int) -> int:
        """Count the SWA rows of a restored window tail, the next decode's pages, and reserved_size."""
        backup = req.kv.retraction_backup
        assert backup is not None
        swa_tail_len = self._restore_swa_tail_len(backup.cpu_tensors, backup.cached_len)
        decode_pages = div_ceil(req.device_len, self.page_size) - div_ceil(
            backup.cached_len, self.page_size
        )
        return swa_tail_len + decode_pages * self.page_size + reserved_size

    def _restore_swa_tail_len(self, backup: torch.Tensor, cached_len: int) -> int:
        """Count the page-aligned SWA tail that a CPU snapshot holds."""
        kv_cache = self.token_to_kv_pool_allocator.get_kvcache()
        assert isinstance(kv_cache, SWAKVPool)
        num_swa = kv_cache.restore_swa_tokens(backup, cached_len)
        # The snapshot's SWA rows start at its page-aligned window cursor; the restored
        # allocation extends them through the last allocated page.
        tail = div_ceil(cached_len, self.page_size) * self.page_size - (cached_len - num_swa)
        assert num_swa >= 0 and tail % self.page_size == 0
        return tail

    def _allocate(
        self,
        needed_pages: int,
        *,
        num_running_reqs: int = 0,
        physical_slots: int | None = None,
        swa_tail_len: int | None = None,
    ) -> torch.Tensor:
        """Allocate whole pages and return their token locations."""
        assert self.token_to_kv_pool_allocator.free_group is None, "Allocate outside free groups."
        pool = self.version_pool
        if pool is None:
            self.check_capacity(needed_pages, num_running_reqs=num_running_reqs)
        evictable = self.prefix_cache.size_info.evictable_size // self.page_size
        free_pages = self.free_size // self.page_size
        if needed_pages > free_pages + evictable:
            raise RuntimeError("KV cache has insufficient logical token handles.")
        needed_slots = (
            needed_pages * pool.slots_per_token
            if pool is not None and physical_slots is None
            else physical_slots
        )
        deficit = self._deficit(needed_pages, needed_slots)
        if deficit > evictable:
            self.check_capacity(needed_pages, num_running_reqs=num_running_reqs)
            raise RuntimeError("KV cache has insufficient physical KV slots.")
        self._evict(deficit)
        allocator = self.token_to_kv_pool_allocator
        need_size = needed_pages * self.page_size
        if self.radix_cache is not None and self.swa_allocator is not None:
            self._evict_swa_for(need_size if swa_tail_len is None else swa_tail_len)
        if swa_tail_len is not None:
            assert self.swa_allocator is not None
            allocated = self.swa_allocator.alloc_swa_tail(need_size, swa_tail_len)
        else:
            allocated = allocator.alloc(need_size)
        if allocated is None:
            raise RuntimeError(
                f"KV cache exhausted: requested {need_size} tokens. {allocator.debug_print()}"
            )
        return allocated

    def _deficit(self, needed_pages: int, needed_slots: int | None = None) -> int:
        """Count the pages to evict before an allocation."""
        free_pages = self.free_size // self.page_size
        deficit = max(0, needed_pages - free_pages)
        if (pool := self.version_pool) is not None:
            if needed_slots is None:
                needed_slots = needed_pages * pool.slots_per_token
            missing_slots = max(0, needed_slots - pool.available_slots)
            deficit = max(deficit, div_ceil(missing_slots, pool.slots_per_token))
        return deficit

    def _evict(self, num_pages: int) -> None:
        if num_pages:
            evicted = self.prefix_cache.evict(num_pages * self.page_size)
            # Eviction must make capacity available to the next allocation immediately.
            self._free(evicted, full_only=self.hybrid_cache is not None)

    def make_available(self, num_pages: int) -> None:
        """Evict prefixes until the given number of available pages is free."""
        self._evict(self._deficit(num_pages))

    def _free(
        self, indices: torch.Tensor, *, reclaimed_versions: int = 0, full_only: bool = False
    ) -> None:
        """Release page-aligned segments of whole pages."""
        if len(indices) > 0:
            pool = self.version_pool
            if pool is not None:
                self._free_versions(
                    indices[:: self.page_size],
                    len(indices) // self.page_size * pool.slots_per_token
                    - pool.core_groups * reclaimed_versions,
                )
            if full_only:
                self.token_to_kv_pool_allocator.free_full(indices)
            else:
                self.token_to_kv_pool_allocator.free(indices)


def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    assert sum((end - start) * page_size for _, start, end in allocation_info) == len(allocated)
    metadata = make_device_tensor(
        [
            [row for row, _, _ in allocation_info],
            [start * page_size for _, start, _ in allocation_info],
            [end * page_size for _, _, end in allocation_info],
        ],
        torch.int32,
        page_table.device,
    )
    assign_req_to_token_pool_func(
        metadata[0], page_table, metadata[1], metadata[2], allocated, len(allocation_info)
    )
