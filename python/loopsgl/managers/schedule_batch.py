# Portions adapted from SGLang's schedule_batch.py.
# Copyright 2023-2024 SGLang Team.
# Licensed under the Apache License, Version 2.0.
# See LICENSES/sglang.txt in the repository root.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal, Tuple

import torch

from loopsgl.core import ForwardBatch, Req
from loopsgl.env import ENV
from loopsgl.kvcache.sconv_pool import SconvCheckpoints
from loopsgl.kvcache.unified_radix_cache import UnifiedCacheHandle
from loopsgl.model_executor.sample import (
    BatchSamplingArgs,
    make_device_tensor,
    make_sampling_seeds,
)
from loopsgl.utils import align_down

if TYPE_CHECKING:
    from loopsgl.managers.scheduler_components.cache import CacheManager
    from loopsgl.managers.scheduler_components.metrics_reporter import PrefillStats
    from loopsgl.model_executor.sample import Sampler


@dataclass
class ScheduleBatch:
    """Persistent scheduler state with GPU tensors updated as membership changes."""

    reqs: List[Req]
    phase: Literal["prefill", "decode"]
    prefill_stats: PrefillStats | None = None
    req_pool_indices: torch.Tensor = field(init=False)
    seq_lens: torch.Tensor = field(init=False)
    extend_lens: torch.Tensor = field(init=False)
    seq_lens_cpu: Tuple[int, ...] = field(init=False)
    extend_lens_cpu: Tuple[int, ...] = field(init=False)
    loop_counts: torch.Tensor | None = field(default=None, init=False)
    sampling_info: BatchSamplingArgs = field(init=False)
    vocab_size: int = field(init=False)
    initialized: bool = field(default=False, init=False)

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def loop_counts_cpu(self) -> Tuple[int, ...] | None:
        """The loop counts of the requests, or None for a model without them."""
        if self.reqs[0].sampling_params.num_loops is None:
            return None
        return tuple(req.sampling_params.num_loops for req in self.reqs)

    def prepare(self, sampler: Sampler, *, prepare_sampling: bool = True) -> None:
        if self.initialized:
            return
        assert self.reqs and all(req.kv.req_pool_idx is not None for req in self.reqs)
        self.seq_lens_cpu = tuple(req.device_len for req in self.reqs)
        self.extend_lens_cpu = tuple(req.extend_len for req in self.reqs)
        self.req_pool_indices = make_device_tensor(
            [req.kv.req_pool_idx for req in self.reqs], torch.int32, sampler.device
        )
        self.seq_lens = make_device_tensor(list(self.seq_lens_cpu), torch.int32, sampler.device)
        self.extend_lens = (
            make_device_tensor(list(self.extend_lens_cpu), torch.int32, sampler.device)
            if self.is_prefill
            else torch.ones_like(self.seq_lens)
        )
        if (loop_counts := self.loop_counts_cpu) is not None:
            self.loop_counts = make_device_tensor(list(loop_counts), torch.int32, sampler.device)
        self.sampling_info = sampler.prepare(self) if prepare_sampling else BatchSamplingArgs(None)
        self.vocab_size = sampler.vocab_size
        self.initialized = True

    def filter_batch(self, keep_indices: List[int]) -> None:
        if keep_indices == list(range(self.size)):
            return
        self.reqs = [self.reqs[i] for i in keep_indices]
        if not self.initialized:
            return
        indices = make_device_tensor(keep_indices, torch.int64, self.seq_lens.device)
        self.req_pool_indices = self.req_pool_indices[indices]
        self.seq_lens = self.seq_lens[indices]
        self.extend_lens = self.extend_lens[indices]
        if self.loop_counts is not None:
            self.loop_counts = self.loop_counts[indices]
        self.seq_lens_cpu = tuple(self.seq_lens_cpu[i] for i in keep_indices)
        self.extend_lens_cpu = tuple(self.extend_lens_cpu[i] for i in keep_indices)
        self.sampling_info = self.sampling_info.filter_batch(
            indices,
            all(req.sampling_params.is_greedy for req in self.reqs),
            need_top_k=any(1 <= req.sampling_params.top_k < self.vocab_size for req in self.reqs),
            need_top_p=any(req.sampling_params.top_p < 1.0 for req in self.reqs),
            need_seeds=any(
                req.sampling_params.sampling_seed is not None and not req.sampling_params.is_greedy
                for req in self.reqs
            ),
            cpu_indices=keep_indices,
        )

    def merge_batch(self, other: ScheduleBatch, vocab_size: int) -> None:
        assert self.initialized and other.initialized and self.phase == other.phase == "decode"
        merged_reqs = self.reqs + other.reqs
        self.sampling_info = self.sampling_info.merge_batch(
            other.sampling_info,
            self.size,
            other.size,
            vocab_size,
            sampling_seeds=(
                make_sampling_seeds(merged_reqs, self.seq_lens.device)
                if not all(req.sampling_params.is_greedy for req in merged_reqs)
                else None
            ),
        )
        self.reqs = self.reqs + other.reqs
        self.req_pool_indices = torch.cat([self.req_pool_indices, other.req_pool_indices])
        self.seq_lens = torch.cat([self.seq_lens, other.seq_lens])
        self.extend_lens = torch.cat([self.extend_lens, other.extend_lens])
        if self.loop_counts is not None:
            self.loop_counts = torch.cat([self.loop_counts, other.loop_counts])
        self.seq_lens_cpu += other.seq_lens_cpu
        self.extend_lens_cpu += other.extend_lens_cpu
        # Keep sampling order stable when an older offloaded request returns.
        self.filter_batch(sorted(range(self.size), key=lambda i: self.reqs[i].uid))

    def get_forward_batch(self) -> ForwardBatch:
        assert self.initialized
        return ForwardBatch(
            size=self.size,
            phase=self.phase,
            req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens,
            extend_lens=self.extend_lens,
            seq_lens_cpu=self.seq_lens_cpu,
            extend_lens_cpu=self.extend_lens_cpu,
            loop_counts=self.loop_counts,
            loop_counts_cpu=self.loop_counts_cpu,
        )

    def maybe_evict_swa(
        self,
        cache_manager: CacheManager,
        *,
        launches_before_result: bool,
        chunked_prefill_size: int,
    ) -> None:
        """Free sliding-window KV that no query of this batch or an in-flight one reads."""
        if not cache_manager.supports_swa():
            return
        eviction_interval = max(1, ENV.SWA_EVICTION_INTERVAL.value)
        window = cache_manager.sliding_window_size
        allocator = cache_manager.token_to_kv_pool_allocator
        allocator.free_group_begin()
        try:
            for req in self.reqs:
                if not self.is_prefill:
                    # In overlap scheduler, we cannot evict swa when
                    # req.decode_batch_idx == 0 since the prev extend batch is
                    # still running. The host length lags one in-flight token.
                    seqlen = req.total_len
                    handle = req.kv.cache_handle
                    if (
                        isinstance(handle, UnifiedCacheHandle)
                        and handle.swa_lock_start < handle.cached_len
                    ):
                        evicted_cursor = handle.swa_lock_start
                        prefix_expired = seqlen - 1 - window >= handle.cached_len
                    else:
                        evicted_cursor = req.kv.swa_evicted_seqlen
                        prefix_expired = False
                    if (
                        req.decode_batch_idx >= 1
                        and req.kv.holds_kv
                        and (
                            seqlen - 1 - window >= evicted_cursor + eviction_interval
                            or prefix_expired
                        )
                    ):
                        self._evict_swa(
                            cache_manager, req, seqlen - 1, eviction_interval=eviction_interval
                        )
                else:
                    pre_len = req.kv.kv_committed_len
                    if launches_before_result:
                        # In chunked prefill case, when the second extend batch is scheduling,
                        # the first extend batch is still running, so we cannot evict swa tokens
                        if req.extend_batch_idx < 2:
                            continue
                        pre_len = (
                            pre_len - chunked_prefill_size if chunked_prefill_size > 0 else pre_len
                        )
                    self._evict_swa(cache_manager, req, pre_len)
        finally:
            allocator.free_group_end()

    @staticmethod
    def _evict_swa(
        cache_manager: CacheManager, req: Req, pre_len: int, *, eviction_interval: int = 1
    ) -> None:
        cache_manager.retire_window(req, pre_len, eviction_interval=eviction_interval)

    def prepare_sconv_checkpoints(self, cache_manager: CacheManager) -> SconvCheckpoints | None:
        """Plan the recurrent states that this forward resumes from and leaves for the cache."""
        if cache_manager.hybrid_cache is None:
            return None
        pool = cache_manager.sconv_state_pool
        assert pool is not None
        plan = SconvCheckpoints()
        if not self.is_prefill:
            for req in self.reqs:
                if req.device_len % cache_manager.sconv_track_interval == 0:
                    # The first step can run before the prompt's checkpoint enters the cache.
                    slot = cache_manager.track_state(
                        req, req.device_len, replace=req.decode_batch_idx > 1
                    )
                    if slot is not None:
                        plan.decode_src.append(pool.request_slot(req.kv.req_pool_idx))
                        plan.decode_dst.append(slot)
            return plan
        for req in self.reqs:
            slot = cache_manager.take_state_restore(req)
            if slot is not None:
                plan.restore_src.append(slot)
                plan.restore_dst.append(pool.request_slot(req.kv.req_pool_idx))
        end = 0
        for req in self.reqs:
            end += req.extend_len
            # A match leaves at least one token to prefill, so a checkpoint after the last token
            # of a prompt would miss its repetition.
            seqlen = align_down(min(req.device_len, req.input_len - 1), cache_manager.page_size)
            new_tokens = seqlen - req.kv.kv_committed_len
            if new_tokens >= pool.min_checkpoint_tokens and new_tokens % pool.checkpoint_grid == 0:
                slot = cache_manager.track_state(req, seqlen)
                if slot is not None:
                    plan.prefill_ends.append(end - (req.device_len - seqlen))
                    plan.prefill_dst.append(slot)
        return plan

    def count_batch_idx(self) -> None:
        """Count this batch for each request after its allocation, as SGLang does."""
        for req in self.reqs:
            if self.is_prefill:
                req.extend_batch_idx += 1
            else:
                req.decode_batch_idx += 1

    def prepare_for_decode(self) -> None:
        assert self.initialized and not self.is_prefill
        # Overlap can still read the submitted lengths on another stream.
        self.seq_lens = self.seq_lens + 1
        self.seq_lens_cpu = tuple(length + 1 for length in self.seq_lens_cpu)
