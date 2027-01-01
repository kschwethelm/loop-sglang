from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, List, Sequence, Tuple

from loopsgl.core import Req
from loopsgl.env import ENV
from loopsgl.kvcache.prefill_budget import (
    DecodeProjection,
    DecodingRequest,
    PrefillBudget,
    estimate_swa_kv_tokens,
)
from loopsgl.kvcache.unified_radix_cache import UnifiedCacheHandle
from loopsgl.managers.schedule_batch import ScheduleBatch
from loopsgl.managers.scheduler_components.metrics_reporter import PrefillStats
from loopsgl.managers.scheduler_components.schedule_policy import SchedulePlanner
from loopsgl.utils import div_ceil, init_logger

if TYPE_CHECKING:
    from loopsgl.kvcache import BaseCacheHandle
    from loopsgl.managers.io_struct import TokenizedGenerateReqInput
    from loopsgl.managers.scheduler_components.cache import CacheManager
    from loopsgl.managers.scheduler_components.decode import DecodeManager
    from loopsgl.managers.scheduler_components.table import TableManager

logger = init_logger(__name__)

# Clip the estimation of max_new_tokens for the request whose max_new_tokens is very large.
# This can prevent the server from being too conservative.
# Note that this only clips the estimation in the scheduler but does not change the stop
# condition. The request can still generate tokens until it hits the unclipped max_new_tokens.
CLIP_MAX_NEW_TOKENS = ENV.CLIP_MAX_NEW_TOKENS_ESTIMATION.value

IGNORE_EOS_RESERVE_TOKENS = 1


# The new-token-ratio admission (memory_budget and the methods from
# _get_running_request_total_token_offset to _decoding_requests) is adapted from SGLang
# main (833eee79): python/sglang/srt/managers/scheduler_components/prefill_admission.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: beam search, host cache hits, state slots, context-parallel padding,
# the tile budget and priority preemption.
# Loops: running_reqs come from the decode manager, which CB and CDB share.
@dataclass
class PrefillAdder:
    token_budget: int
    chunk_budget: int | None
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager
    watermark: float
    has_running_reqs: bool
    reserve_decode: bool = False
    # Window retirement guards, as ScheduleBatch.maybe_evict_swa takes them: whether a
    # launched forward may still read KV rows, and the chunk size that bounds its reads.
    forward_in_flight: bool = True
    chunked_prefill_size: int = -1
    reserved_prefill_size: int = 0
    # SWA tokens reserved by this round's admissions, as in SGLang's SWAPrefillBudget.
    swa_offset: int = 0
    admitted: int = 0
    log_input_tokens: int = 0
    log_hit_tokens: int = 0
    # SGLang's admission charges each request's estimated decode: running requests at
    # new_token_ratio, admitted ones at their clipped max_new_tokens. None admits by the
    # prompt and the next decode step alone.
    new_token_ratio: float | None = None
    running_reqs: Sequence[Req] = ()
    can_run_list: List[Req] = field(default_factory=list)
    memory_budget: PrefillBudget | None = field(default=None, init=False)
    # Whether a request of this batch stays unfinished, as SGLang's has_chunked_req. The others
    # must then fit whole: they wait for its checkpoint instead of computing its prefix again.
    has_chunked_req: bool = field(default=False, init=False)
    # Set when a committed request leaves no capacity, as SGLang's budget_state NO_TOKEN.
    no_token: bool = field(default=False, init=False)
    _running_decode_tokens: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.new_token_ratio is None:
            return
        self.memory_budget = PrefillBudget(self.cache_manager)
        # Estimate the offset in the remaining token space
        self.memory_budget.total_offset += sum(
            self._get_running_request_total_token_offset(r) for r in self.running_reqs
        )
        # SGLang's _decode_headroom; that name belongs to the decode-page headroom here.
        self._decode_projection_headroom = max(1.0, ENV.DECODE_PROJECTION_HEADROOM.value)

    def _get_running_request_total_token_offset(self, req: Req) -> float:
        # Fixed-length requests cannot benefit from the early-EOS estimate.
        assert self.new_token_ratio is not None
        ratio = 1.0 if req.sampling_params.ignore_eos else self.new_token_ratio
        return (
            min(
                (req.sampling_params.max_new_tokens - len(req.output_ids)),
                CLIP_MAX_NEW_TOKENS,
            )
            * ratio
        )

    def _admitted_decode_tokens(self, req: Req) -> int:
        """Remaining decode tokens charged when a request is admitted or restored, clipped."""
        return min(
            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
            CLIP_MAX_NEW_TOKENS,
        )

    def _swa_new_tokens(self, req: Req) -> int:
        """Tokens a request may still decode, for SWA headroom sizing.
        Remaining, then clipped: clip-then-subtract would zero out a request
        that has already generated >= CLIP tokens but still has a long decode
        ahead, under-reserving its window."""
        return min(
            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
            CLIP_MAX_NEW_TOKENS,
        )

    def _check_prefill_budget(self, req: Req, *, extend_input_len: int, cached_len: int) -> bool:
        """Whether the estimated decodes leave room for ``req``. A request of an
        exact length runs the exact decodes to their ends, fewest left first,
        instead of charging them all at once.

        Added: with no request holding KV the check passes, so a request whose estimate
        exceeds the pool runs alone instead of waiting for memory nothing will free.
        """
        if self.memory_budget is None or not self.has_running_reqs:
            return True
        total_tokens = extend_input_len + self._swa_new_tokens(req) + self.cache_manager.page_size
        if not self._exact_length(req):
            return self.memory_budget._future_fits(total_tokens, None)
        paged_input = self._paged_input(req, extend_input_len)
        # Charging every decode at once bounds the projection's peak from above:
        # what the bound admits, the projection admits.
        return self.memory_budget._future_fits(
            total_tokens, self._decode_bound(req, paged_input)
        ) or self.memory_budget._future_fits(
            total_tokens, self._decode_projection(req, paged_input, cached_len)
        )

    def _decode_projection(self, req: Req, paged_input: int, cached_len: int) -> DecodeProjection:
        running, admitted = list(self.running_reqs), [*self.can_run_list, req]
        return DecodeProjection(
            requests=self._decoding_requests([*running, *admitted], req, cached_len),
            paged_input=paged_input,
            reserve_tokens=IGNORE_EOS_RESERVE_TOKENS,
            upfront_tokens=self._estimated_tokens(running, running=True)
            + self._estimated_tokens(admitted, running=False),
            headroom=self._decode_projection_headroom,
        )

    def _decode_bound(self, req: Req, paged_input: int) -> DecodeProjection:
        if self._running_decode_tokens is None:
            running = list(self.running_reqs)
            self._running_decode_tokens = self._exact_tokens(running) + self._estimated_tokens(
                running, running=True
            )
        admitted = [*self.can_run_list, req]
        return DecodeProjection.at_once(
            self._running_decode_tokens
            + self._exact_tokens(admitted)
            + self._estimated_tokens(admitted, running=False),
            paged_input=paged_input,
            reserve_tokens=IGNORE_EOS_RESERVE_TOKENS,
            headroom=self._decode_projection_headroom,
        )

    def _paged_input(self, req: Req, prompt_tokens: int) -> int:
        """Rows the admitted prompts still allocate: ``req``'s whole prompt,
        its overhead, and each admitted chunk's rest."""
        assert self.memory_budget is not None
        rests = sum(
            self.memory_budget.ceil_paged_tokens(rest)
            for r in self.can_run_list
            if (rest := r.input_len - r.device_len) > 0
        )
        return (
            self.memory_budget.ceil_paged_tokens(prompt_tokens)
            + self.cache_manager.page_size
            + rests
        )

    def _exact_length(self, req: Req) -> bool:
        """Whether ``req`` decodes exactly its ``max_new_tokens``, one token a step."""
        return req.sampling_params.ignore_eos

    def _tokens_left(self, req: Req) -> int:
        return req.sampling_params.max_new_tokens - len(req.output_ids)

    def _exact_tokens(self, reqs: Iterable[Req]) -> float:
        """What the exact-length ``reqs`` decode to their ends, with the
        reserve of each."""
        tokens_left = (self._tokens_left(r) for r in reqs if self._exact_length(r))
        return sum(t + IGNORE_EOS_RESERVE_TOKENS for t in tokens_left if t > 0)

    def _estimated_tokens(self, reqs: Iterable[Req], *, running: bool) -> float:
        """What the other ``reqs`` may decode, as the total budget charges
        them: a running request at the decode ratio, an admitted one whole."""
        return sum(
            (
                self._get_running_request_total_token_offset(r)
                if running
                else self._admitted_decode_tokens(r)
            )
            for r in reqs
            if not self._exact_length(r)
        )

    def _decoding_requests(
        self, reqs: Iterable[Req], candidate: Req, candidate_cached_len: int
    ) -> List[DecodingRequest]:
        """Only input prefixes are shared, and the prefix cache holds them.

        Removed features: prefix paths, so the projection never releases a cached
        prefix; SGLang releases it when its last user finishes.
        """
        shares_prefixes = self.cache_manager.supports_prefix_sharing()
        requests = []
        for r in reqs:
            tree_tokens = 0
            if shares_prefixes:
                handle = r.kv.cache_handle
                tree_tokens = (
                    candidate_cached_len if r is candidate or handle is None else handle.cached_len
                )
            requests.append(
                DecodingRequest(
                    tokens_left=(self._tokens_left(r) if self._exact_length(r) else 0),
                    private_tokens=r.origin_input_len + len(r.output_ids) - tree_tokens,
                )
            )
        return requests

    def _has_capacity(self) -> bool:
        assert self.memory_budget is not None
        if not self.memory_budget.has_capacity():
            return False
        swa_allocator = self.cache_manager.swa_allocator
        return swa_allocator is None or self.cache_manager.swa_available_size > self.swa_offset

    def check_restore(self, req: Req) -> bool:
        """Whether this admission readmits a retracted request whose KV is offloaded.

        SGLang readmits a retracted request through PrefillAdder.add_one_req and
        recomputes it; offload restores the same rows from CPU memory.
        """
        if self.no_token:
            return False
        return self._check_prefill_budget(req, extend_input_len=req.total_len, cached_len=0)

    def commit_restore(self, req: Req) -> None:
        """Charge a restored request's remaining decode; its KV pages are already allocated."""
        if self.memory_budget is not None:
            self.memory_budget.total_offset += self._admitted_decode_tokens(req)
            self.no_token = not self._has_capacity()
        self.can_run_list.append(req)
        self.has_running_reqs = True

    def _decode_headroom(self, req: Req) -> int:
        return (
            int(
                self.reserve_decode
                and req.output_len > 1
                and req.input_len % self.cache_manager.page_size == 0
            )
            * self.cache_manager.page_size
        )

    def swa_tokens(
        self, extend_input_len: int, max_new_tokens: int, chunk_limit: int | None
    ) -> int:
        return estimate_swa_kv_tokens(
            extend_input_len,
            max_new_tokens,
            sliding_window_size=self.cache_manager.sliding_window_size
            + self.cache_manager.window_checkpoint_interval,
            page_size=self.cache_manager.page_size,
            allocation_limit=chunk_limit,
        )

    def _swa_chunk_limit(self, req: Req, cached_len: int) -> Tuple[bool, int | None]:
        """Check the SWA reservation of the next chunk and cap chunks that never fit."""
        swa_allocator = self.cache_manager.swa_allocator
        chunk_limit = self.chunk_budget
        if swa_allocator is None:
            return True, chunk_limit
        page_size = self.cache_manager.page_size
        # The whole remaining extend is priced; chunk_limit bounds its allocated part.
        extend_input_len = div_ceil(req.input_len - cached_len, page_size) * page_size
        needed = self.swa_tokens(extend_input_len, self._swa_new_tokens(req), chunk_limit)
        remaining_window_tokens = self.cache_manager.swa_available_size - self.swa_offset
        if needed < remaining_window_tokens:
            return True, chunk_limit
        # Only permanent shortfalls may shrink a chunk. Transient pressure waits
        # so a new prefill does not consume running decodes' window headroom.
        cap = 0
        if needed >= swa_allocator.size_swa:
            headroom = self.swa_tokens(0, self._swa_new_tokens(req), chunk_limit)
            cap = max(0, (remaining_window_tokens - headroom) // page_size * page_size)
        if chunk_limit is None or cap <= 0:
            if not self.has_running_reqs:
                raise RuntimeError(
                    f"SWA KV cache exhausted: request {req.uid} needs {needed} SWA tokens, "
                    f"{remaining_window_tokens} available, {swa_allocator.size_swa} total. "
                    "Increase --swa-full-tokens-ratio or enable chunked prefill."
                )
            return False, None
        return True, min(chunk_limit, cap)

    def _swa_continuation_limit(self, req: Req) -> int | None:
        """Size the next chunk of an admitted request by the free SWA rows, or 0 to park it."""
        swa_allocator = self.cache_manager.swa_allocator
        if swa_allocator is None:
            return self.chunk_budget
        # Window eviction before allocation frees the older rows, so only this chunk's
        # rows need to fit, as in SGLang's SWAPrefillBudget.available_chunk_tokens.
        remain_len = req.input_len - req.kv.kv_committed_len
        available = self.cache_manager.swa_available_size - self.swa_offset
        available -= self.cache_manager.page_size
        chunk_limit = remain_len if self.chunk_budget is None else self.chunk_budget
        return max(0, min(chunk_limit, available))

    def _continuation_limit(self, req: Req) -> int:
        """Size the next chunk of an admitted request by the free KV, or 0 to park it."""
        remain_len = req.input_len - req.kv.kv_committed_len
        max_len = remain_len if self.chunk_budget is None else min(remain_len, self.chunk_budget)
        limit = self._swa_continuation_limit(req)
        limit = max_len if limit is None else min(limit, max_len)
        if self.memory_budget is not None:
            limit = self.memory_budget.available_chunk_tokens(limit) or 0
        else:
            # Greedy admission has no budget, but the running decodes may have taken the
            # rest of the prompt's room since its admission.
            available = self.cache_manager.get_prefill_available_size(self.reserved_size)
            limit = min(limit, available)
        # The free rows of the request's last page need no memory. Without them, a request that
        # owns the last page of the pool could never finish its prompt.
        own_len = req.kv.kv_allocated_len - req.kv.kv_committed_len
        return max(limit, min(own_len, max_len), 0)

    def _floor_chunked_tokens(self, trunc_len: int) -> int:
        """Round a truncated chunk down to where recurrent states can leave a checkpoint, as
        SGLang's floor_chunked_tokens, but keep a chunk that would have no token left."""
        if self.cache_manager.hybrid_cache is None:
            return trunc_len
        assert self.cache_manager.sconv_state_pool is not None
        grid = self.cache_manager.sconv_state_pool.checkpoint_grid
        return trunc_len // grid * grid or trunc_len

    def _branch_chunk_limit(self, req: Req, full_hit_len: int, cached_len: int) -> int | None:
        """End the first chunk where other prompts branched off, if no state is cached there.

        The prefill repeats the tokens up to the branch once and leaves a checkpoint, as in
        SGLang's _mamba_branch_cut.
        """
        if self.chunk_budget is None or self.has_chunked_req:
            return None  # without chunked prefill, or with an unfinished request in the batch
        page_size = self.cache_manager.page_size
        if full_hit_len <= cached_len or req.input_len - full_hit_len < page_size:
            return None
        return full_hit_len - cached_len

    def _try_allocate_one(
        self,
        req: Req,
        use_prefix_cache: bool = True,
        use_host_cache: bool = True,
        host_loaded: int = 0,
    ) -> Tuple[BaseCacheHandle, int, int | None, int] | None:
        if self.table_manager.available_size == 0:
            return None

        handle, host_handle = self.cache_manager.match_req(
            req, max_len=None if use_prefix_cache else 0
        )
        cached_len = handle.cached_len
        if (
            self.chunk_budget is None
            and self.admitted
            and req.input_len - cached_len >= self.token_budget
        ):
            return None
        page_size = self.cache_manager.page_size
        needed_pages = div_ceil(req.input_len, page_size) - div_ceil(cached_len, page_size)
        watermark = self.watermark if self.has_running_reqs else 0.0
        decode_size = self._decode_headroom(req) if self.has_running_reqs else 0
        required_size = needed_pages * page_size + self.reserved_prefill_size
        reserved_decode = self.reserved_size + decode_size
        if self.has_running_reqs and required_size > self.cache_manager.get_prefill_available_size(
            reserved_decode, watermark
        ):
            return None
        self.cache_manager.lock(handle)
        # Locked window rows no longer count as available.
        try:
            fits, chunk_limit = self._swa_chunk_limit(req, cached_len)
        except RuntimeError:
            self.cache_manager.unlock(handle)
            if cached_len > 0:
                # The cached window and the request's own do not fit together, so compute both.
                return self._try_allocate_one(req, use_prefix_cache=False)
            raise
        if not fits:
            return self.cache_manager.unlock(handle)
        if not self.has_running_reqs:
            try:
                self.cache_manager.check_capacity(needed_pages, is_prefill=True)
            except RuntimeError:
                self.cache_manager.unlock(handle)
                raise
        # The lock keeps the matched prefix out of the evictable budget, as SGLang's
        # selection pins it.
        if required_size > self.cache_manager.get_prefill_available_size(
            reserved_decode, watermark
        ) or not self._check_prefill_budget(
            req, extend_input_len=req.input_len - cached_len, cached_len=cached_len
        ):
            return self.cache_manager.unlock(handle)
        load_back = host_handle is not None and use_host_cache
        reusable_len = host_handle.cached_len if load_back else cached_len
        if (
            self.has_chunked_req
            and chunk_limit is not None
            and req.input_len - reusable_len > chunk_limit
        ):
            return self.cache_manager.unlock(handle)
        # As SGLang's init_load_back: only for a request that the device can take.
        if load_back:
            assert isinstance(host_handle, UnifiedCacheHandle)
            self.cache_manager.unlock(handle)
            self.cache_manager.load_back(host_handle)
            loaded = max(0, host_handle.cached_len - cached_len)
            return self._try_allocate_one(req, use_host_cache=False, host_loaded=loaded)

        table_idx = self.table_manager.allocate()
        if cached_len > 0:  # NOTE: set the cached part
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]
            page_entry = self.table_manager.page_table[table_idx][:cached_len]
            device_ids.copy_(req.fill_ids[:cached_len].pin_memory(), non_blocking=True)
            page_entry.copy_(handle.get_matched_indices())
        if isinstance(handle, UnifiedCacheHandle):
            assert self.cache_manager.radix_cache is not None
            self.cache_manager.radix_cache.record_hit(handle)
        if self.cache_manager.hybrid_cache is not None:
            assert isinstance(handle, UnifiedCacheHandle)
            req.kv.swa_evicted_seqlen = cached_len
            self.cache_manager.plan_state_restore(req, handle)
            branch_limit = self._branch_chunk_limit(req, handle.full_hit_len, cached_len)
            if branch_limit is not None:
                chunk_limit = min(branch_limit, chunk_limit or branch_limit)

        return handle, table_idx, chunk_limit, min(host_loaded, cached_len)

    def _add_one_req(
        self,
        req: Req,
        cache_handle: BaseCacheHandle,
        table_idx: int,
        cached_len: int,
        chunk_limit: int | None = None,
    ) -> Req:
        remain_len = req.input_len - cached_len
        chunk_size = remain_len
        if chunk_limit is not None and chunk_limit < remain_len:
            chunk_size = self._floor_chunked_tokens(chunk_limit)
        self.admitted += 1
        is_chunked = chunk_size < remain_len
        self.has_chunked_req |= is_chunked
        self.token_budget -= chunk_size
        if self.chunk_budget is not None:
            self.chunk_budget -= chunk_size
        self.log_input_tokens += chunk_size
        # Budget the full remaining prompt so later admissions cannot strand a chunked prefill.
        page_size = self.cache_manager.page_size
        self.reserved_prefill_size += (
            div_ceil(req.input_len, page_size) - div_ceil(cached_len, page_size)
        ) * page_size
        self.reserved_size += self._decode_headroom(req)
        if self.memory_budget is not None:
            self.memory_budget.reserve(
                chunk_size, 0 if is_chunked else self._admitted_decode_tokens(req)
            )
        self.can_run_list.append(req)
        if self.cache_manager.swa_allocator is not None:
            # A non-final chunk reserves no decode tokens; its last chunk reserves them.
            self.swa_offset += self.swa_tokens(
                div_ceil(chunk_size, page_size) * page_size,
                0 if is_chunked else self._swa_new_tokens(req),
                chunk_limit,
            )
        self.has_running_reqs = True
        # NOTE: update the tokens ids only; new pages will be allocated in the scheduler
        _slice = slice(cached_len, cached_len + chunk_size)
        device_ids = self.table_manager.token_pool[table_idx, _slice]
        device_ids.copy_(req.fill_ids[_slice].pin_memory(), non_blocking=True)
        req.kv.req_pool_idx = table_idx
        req.kv.cache_handle = cache_handle
        req.kv.kv_committed_len = cached_len
        req.kv.kv_allocated_len = max(req.kv.kv_allocated_len, cached_len)
        req.device_len = cached_len + chunk_size
        if is_chunked:
            req.inflight_middle_chunks += 1
        return req

    def try_add_one(self, req: Req) -> Req | None:
        if self.token_budget <= 0 or (self.chunk_budget is not None and self.chunk_budget <= 0):
            return None

        if req.kv.holds_kv:
            if (
                self.chunk_budget is None
                and self.admitted
                and req.input_len - req.kv.kv_committed_len >= self.token_budget
            ):
                return None
            assert req.kv.cache_handle is not None and req.kv.req_pool_idx is not None
            # Retire the window rows this chunk no longer reads before sizing it: the batch's
            # own maybe_evict_swa runs only after admission, so a chunked request whose
            # expired rows fill the SWA pool could never continue.
            ScheduleBatch([req], "prefill").maybe_evict_swa(
                self.cache_manager,
                launches_before_result=self.forward_in_flight,
                chunked_prefill_size=self.chunked_prefill_size,
            )
            chunk_limit = self._continuation_limit(req)
            if chunk_limit == 0:
                return None
            return self._add_one_req(
                req=req,
                cache_handle=req.kv.cache_handle,
                table_idx=req.kv.req_pool_idx,
                cached_len=req.kv.kv_committed_len,
                chunk_limit=chunk_limit,
            )

        if self.no_token:
            return None
        if resource := self._try_allocate_one(req):
            cache_handle, table_idx, chunk_limit, host_cached_tokens = resource
            self.log_hit_tokens += cache_handle.cached_len
            # Only calculate cached_tokens once: a retracted request may match its own prefix.
            if req.retraction_count == 0:
                req.cached_tokens = cache_handle.cached_len
                req.host_cached_tokens = host_cached_tokens
            added = self._add_one_req(
                req=req,
                cache_handle=cache_handle,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
                chunk_limit=chunk_limit,
            )
            # This verdict controls the next candidate, not the committed request.
            if self.memory_budget is not None:
                self.no_token = not self._has_capacity()
            return added

        return None


@dataclass
class PrefillManager:
    cache_manager: CacheManager
    table_manager: TableManager
    decode_manager: DecodeManager
    min_free_slots_delay: int | None = None
    watermark: float = 0.0
    reserve_decode: bool = False
    chunk_budget: int | None = None
    pending_list: List[Req] = field(default_factory=list)
    schedule_policy: str = "fcfs"
    schedule_planner: SchedulePlanner = field(init=False)

    def __post_init__(self) -> None:
        self.schedule_planner = SchedulePlanner(self.schedule_policy, self.cache_manager)

    def add_one_req(self, req: TokenizedGenerateReqInput) -> None:
        self.pending_list.append(
            Req(
                req.uid,
                req.input_ids,
                req.sampling_params,
                return_logprob=req.return_logprob,
                logprob_start_len=req.logprob_start_len,
                top_logprobs_num=req.top_logprobs_num,
                filler_seed=req.filler_seed,
                require_reasoning=req.require_reasoning,
            )
        )

    def add_retracted_req(self, req: Req) -> None:
        assert req.is_retracted and not req.kv.holds_kv
        req.prepare_for_prefill()
        self.pending_list.append(req)

    def schedule_next_batch(
        self,
        prefill_budget: int,
        *,
        reserved_size: int = 0,
        allow_new_requests: bool = True,
        forward_in_flight: bool = True,
        new_token_ratio: float | None = None,
    ) -> ScheduleBatch | None:
        """Admit the next prefill batch.

        forward_in_flight says whether a launched forward may still read KV rows.
        new_token_ratio selects SGLang's admission; None admits greedily.
        """
        if len(self.pending_list) == 0:
            return None
        # Chunked prefills stay at the front and already own a request slot.
        if (
            self.min_free_slots_delay is not None
            and self.min_free_slots_delay > 1
            and self.decode_manager.runnable
            and self.table_manager.available_size < self.min_free_slots_delay
            and not self.pending_list[0].kv.holds_kv
        ):
            return None

        # Chunked requests stay ahead of the ranked ones.
        num_chunked = sum(req.kv.holds_kv for req in self.pending_list)
        if allow_new_requests and self.table_manager.available_size > 0:
            self.pending_list[num_chunked:] = self.schedule_planner.calc_priority(
                self.pending_list[num_chunked:]
            )

        adder = PrefillAdder(
            token_budget=prefill_budget,
            chunk_budget=self.chunk_budget,
            reserved_size=reserved_size,
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
            watermark=self.watermark,
            has_running_reqs=self.table_manager.allocated_size > 0,
            reserve_decode=self.reserve_decode,
            forward_in_flight=forward_in_flight,
            chunked_prefill_size=self.chunk_budget or -1,
            new_token_ratio=new_token_ratio,
            running_reqs=self.decode_manager.sorted_running_reqs(),
        )
        reqs: List[Req] = []
        chunked_list: List[Req] = []
        for pending_req in self.pending_list:
            if not allow_new_requests and not pending_req.kv.holds_kv:
                break
            if req := adder.try_add_one(pending_req):
                if req.device_len < req.input_len:
                    chunked_list.append(req)
                reqs.append(req)
            else:
                break  # We cannot add more requests
        if len(reqs) == 0:
            return None
        self.pending_list = chunked_list + self.pending_list[len(reqs) :]
        return ScheduleBatch(
            reqs=reqs,
            phase="prefill",
            prefill_stats=PrefillStats(
                log_input_tokens=adder.log_input_tokens,
                log_hit_tokens=adder.log_hit_tokens,
                num_new_seqs=len(reqs),
                num_running_reqs=len(self.decode_manager.running_reqs),
            ),
        )

    @property
    def has_chunked_req(self) -> bool:
        """Whether a partly prefilled request waits for its next chunk."""
        return any(req.kv.holds_kv for req in self.pending_list)

    def abort_req(self, uid: int) -> Req | None:
        for i, req in enumerate(self.pending_list):
            if req.uid == uid:
                self.pending_list.pop(i)
                return req
        return None

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0
