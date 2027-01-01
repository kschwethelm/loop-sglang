from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Dict, List, Literal

import torch

from loopsgl.core import ForwardBatch, get_global_ctx
from loopsgl.distributed import get_tp_info
from loopsgl.env import ENV
from loopsgl.kvcache.swa_memory_pool import SWAKVPool
from loopsgl.utils import div_even, init_logger

from .base import BaseAttnBackend, BaseAttnMetadata
from .metadata import create_flashinfer_kv_indices
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
        CUDAGraphBatchDecodeWithPagedKVCacheWrapper,
    )

    from loopsgl.models import ModelConfig


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << math.ceil(math.log2(n))


logger = init_logger(__name__)


@dataclass
class FICaptureData(BaseCaptureData):
    @property
    def one_tensor(self) -> torch.Tensor:
        return self.seq_lens

    @property
    def indices(self) -> torch.Tensor:
        return self.page_table


@dataclass
class FIMetadata(BaseAttnMetadata):
    # fmt: off
    cu_seqlens_q_cpu:   torch.Tensor  # on cpu
    cu_seqlens_k_cpu:   list[torch.Tensor]  # on cpu, one per wrapper
    cu_seqlens_q_gpu:   torch.Tensor  # on gpu
    indices:            list[torch.Tensor]  # on gpu, one per wrapper
    last_page_len_cpu:  torch.Tensor  # on cpu
    num_qo_heads:       int
    num_kv_heads:       int
    head_dim:           int
    page_size:          Literal[1] # currently only support page_size=1
    pos_encoding_mode:  str
    seq_lens_cpu:       list[torch.Tensor]  # on cpu, one per wrapper
    dtype:              torch.dtype
    wrappers:           list[BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper]
    initialized:        bool = False
    swa_out_cache_loc:  torch.Tensor | None = None  # on gpu, hybrid SWA memory only
    # fmt: on

    def __post_init__(self) -> None:
        assert self.page_size == 1, "Currently only page_size=1 is supported."
        assert (
            all(tensor.is_cpu for tensor in self.cu_seqlens_k_cpu)
            and self.cu_seqlens_q_cpu.is_cpu
            and self.cu_seqlens_q_gpu.is_cuda
            and all(tensor.is_cuda for tensor in self.indices)
            and self.last_page_len_cpu.is_cpu
            and all(tensor.is_cpu for tensor in self.seq_lens_cpu)
        )

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1


class FlashInferBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        assert config.head_dim in (
            64,
            128,
            256,
            512,
        ), "Unsupported FlashInfer head dimension; use the fa attention backend."

        self.config = config
        self.kvcache = get_global_ctx().kv_cache
        self.device = self.kvcache.device
        self.float_workspace_buffer = torch.empty(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        # As in SGLang, windowed models plan sliding-window layers (index 0) and full-attention
        # layers (index 1) separately, because they read different KV indices.
        self.window_lefts = [-1]
        if config.sliding_window_size >= 0:
            self.window_lefts = [config.sliding_window_size, -1]
        self.num_wrappers = len(self.window_lefts)
        self.prefill_wrappers: list[BatchPrefillWithPagedKVCacheWrapper] = []
        self.decode_wrappers: list[BatchDecodeWithPagedKVCacheWrapper] = []
        for _ in range(self.num_wrappers):
            prefill_wrapper, decode_wrapper = self._create_wrapper_pair()
            self.prefill_wrappers.append(prefill_wrapper)
            self.decode_wrappers.append(decode_wrapper)

        # initialize some data members
        tp_size = get_tp_info().size
        self.qo_head_local = div_even(self.config.num_qo_heads, tp_size)
        self.kv_head_local = div_even(self.config.num_kv_heads, tp_size, allow_replicate=True)

        self.cached_ones_cpu: torch.Tensor = torch.tensor([], dtype=torch.int32, pin_memory=True)
        # for cuda graph
        self.capture_bs: List[int] = []
        self.max_graph_bs = 0
        self.graph_wrappers: Dict[int, list[CUDAGraphBatchDecodeWithPagedKVCacheWrapper]] = {}
        self.capture: FICaptureData | None = None
        # Indices and offsets read by each wrapper, for eager batches and graph replay.
        empty = torch.empty(0, dtype=torch.int32, device=self.device)
        self.kv_indices = [empty] * self.num_wrappers
        self.cu_seqlens_k = [empty] * self.num_wrappers
        self.capture_indices: list[torch.Tensor] = []
        self.capture_indptr: list[torch.Tensor] = []
        # Sliding-window layers read a separate pool through translated locations.
        self.swa_kv_pool = self.kvcache if isinstance(self.kvcache, SWAKVPool) else None
        self.use_sliding_window_kv_pool = self.swa_kv_pool is not None
        if self.use_sliding_window_kv_pool:
            assert self.window_lefts[0] >= 0, "Hybrid SWA memory needs a sliding window."
        self.swa_out_cache_loc = empty
        self.cuda_graph_swa_out_cache_loc = empty
        self.last_event = torch.cuda.Event()
        self.last_event.record()

    def _create_wrapper_pair(
        self,
    ) -> tuple[BatchPrefillWithPagedKVCacheWrapper, BatchDecodeWithPagedKVCacheWrapper]:
        """Create prefill and decode wrappers that share one int workspace."""
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            backend="fa2",  # flashinfer fa3 is slow, use fa2 instead
        )
        decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            use_tensor_cores=self.use_tensor_cores,
            kv_layout="NHD",
            backend="fa2",  # flashinfer fa3 is slow, use fa2 instead
        )
        # NOTE: some hack to reuse the int_workspace_buffer
        decode_wrapper._int_workspace_buffer = prefill_wrapper._int_workspace_buffer
        return prefill_wrapper, decode_wrapper

    def _initialize_metadata_once(self, metadata: FIMetadata) -> None:
        if metadata.initialized:
            return

        metadata.initialized = True
        # FlashInfer planning reuses a pinned host staging buffer and launches an
        # async H2D copy. Wait here before the next plan mutates that host buffer.
        self.last_event.synchronize()
        for idx in range(self.num_wrappers):
            self._plan(metadata, idx)
        self.last_event.record()

    def _plan(self, metadata: FIMetadata, idx: int) -> None:
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        wrapper = metadata.wrappers[idx]
        if isinstance(wrapper, BatchDecodeWithPagedKVCacheWrapper):
            wrapper.plan(
                indptr=metadata.cu_seqlens_k_cpu[idx],
                indices=metadata.indices[idx],
                last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu[idx],
                data_type=metadata.dtype,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
            )
        else:
            wrapper.plan(
                qo_indptr=metadata.cu_seqlens_q_cpu,
                paged_kv_indptr=metadata.cu_seqlens_k_cpu[idx],
                paged_kv_indices=metadata.indices[idx],
                paged_kv_last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim_qk=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu[idx],
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
                causal=True,
                # The trim is per request; this bounds each query of a chunk exactly.
                window_left=self.window_lefts[idx],
            )

    def _get_ones_cpu(self, bs: int) -> torch.Tensor:
        if bs <= len(self.cached_ones_cpu):
            return self.cached_ones_cpu[:bs]
        # padding to next pow of 2
        next_len = _next_power_of_2(bs)
        self.cached_ones_cpu = torch.ones(next_len, dtype=torch.int32, pin_memory=True)
        return self.cached_ones_cpu[:bs]

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: ForwardBatch,
        *,
        sliding_window_size: int = -1,
    ) -> torch.Tensor:
        def _flatten_cache(cache: torch.Tensor) -> torch.Tensor:  # treat page = 1
            return cache.view(-1, 1, cache.shape[2], cache.shape[3])

        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        self._initialize_metadata_once(metadata)
        out_loc = batch.out_loc
        if self.swa_kv_pool is not None and self.swa_kv_pool.is_swa_layer(layer_id):
            assert metadata.swa_out_cache_loc is not None and sliding_window_size >= 0
            out_loc = metadata.swa_out_cache_loc
        self.kvcache.store_kv(k, v, out_loc, layer_id)
        kv_cache = (self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id))
        kv_cache = (_flatten_cache(kv_cache[0]), _flatten_cache(kv_cache[1]))
        wrapper = metadata.wrappers[self._get_wrapper_idx(sliding_window_size)]
        return wrapper.run(q=q, paged_kv_cache=kv_cache)

    def _get_wrapper_idx(self, sliding_window_size: int) -> int:
        assert sliding_window_size in self.window_lefts
        return self.window_lefts.index(sliding_window_size)

    def prepare_metadata(self, batch: ForwardBatch) -> None:
        padded_size = batch.padded_size
        seqlens_q = list(batch.extend_lens_cpu)
        seqlens_k = list(batch.seq_lens_cpu)
        cached_lens = [k - q for k, q in zip(seqlens_k, seqlens_q)]
        max_seqlen_q = max(seqlens_q)
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        device = self.device
        if max_seqlen_q == 1:  # decode with all extend_len = 1
            cu_seqlens_q_cpu = torch.arange(0, padded_size + 1, **CPU_KWARGS)
        elif all(l == 0 for l in cached_lens):  # prefill with no cache hit
            cu_seqlens_q_cpu = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        else:  # normal extend prefill, with partial cache hit
            cu_seqlens_q_cpu = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)

        cu_seqlens_k_cpu, seq_lens_cpu, indices = [], [], []
        for idx, window_left in enumerate(self.window_lefts):
            kv_lens_cpu, kv_lens, kv_start_idx = seqlens_k, batch.seq_lens, None
            if window_left >= 0:
                # Keep the window behind the first query of each request, as SGLang does.
                kv_lens_cpu = [min(k, window_left + q) for k, q in zip(seqlens_k, seqlens_q)]
                kv_lens = torch.minimum(batch.seq_lens, batch.extend_lens + window_left)
                kv_start_idx = batch.seq_lens - kv_lens
            seq_lens_cpu.append(torch.tensor(kv_lens_cpu, **CPU_KWARGS))
            cu_seqlens_k_cpu.append(torch.tensor([0] + kv_lens_cpu, **CPU_KWARGS).cumsum_(dim=0))

            if self.cu_seqlens_k[idx].numel() < padded_size + 1:
                self.cu_seqlens_k[idx] = torch.empty(
                    _next_power_of_2(padded_size + 1), dtype=torch.int32, device=device
                )
            indptr = self.cu_seqlens_k[idx][: padded_size + 1]
            indptr[0].zero_()
            torch.cumsum(kv_lens, dim=0, out=indptr[1:])
            num_kv_indices = sum(kv_lens_cpu)
            if self.capture is not None and batch.is_decode and padded_size in self.capture_bs:
                # Gather directly into the indices buffer owned by graph replay.
                kv_indices = self.capture_indices[idx][:num_kv_indices]
            else:
                if self.kv_indices[idx].numel() < num_kv_indices:
                    self.kv_indices[idx] = torch.empty(
                        _next_power_of_2(num_kv_indices), dtype=torch.int32, device=device
                    )
                kv_indices = self.kv_indices[idx][:num_kv_indices]
            assert kv_indices.numel() == num_kv_indices
            create_flashinfer_kv_indices(
                get_global_ctx().page_table,
                batch.req_pool_indices,
                kv_lens,
                indptr,
                kv_indices,
                kv_start_idx,
            )
            if self.use_sliding_window_kv_pool and window_left >= 0:
                assert isinstance(self.kvcache, SWAKVPool)
                kv_indices.copy_(self.kvcache.translate_loc_from_full_to_swa(kv_indices))
            indices.append(kv_indices)

        swa_out_cache_loc = None
        if self.use_sliding_window_kv_pool:
            assert isinstance(self.kvcache, SWAKVPool)
            n = batch.out_loc.numel()
            if self.capture is not None and batch.is_decode and padded_size in self.capture_bs:
                # Graph replay writes through the buffer bound at capture time.
                swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[:n]
            else:
                if self.swa_out_cache_loc.numel() < n:
                    self.swa_out_cache_loc = torch.empty(
                        _next_power_of_2(n), dtype=torch.int32, device=device
                    )
                swa_out_cache_loc = self.swa_out_cache_loc[:n]
            swa_out_cache_loc.copy_(self.kvcache.translate_loc_from_full_to_swa(batch.out_loc))

        batch.attn_metadata = FIMetadata(
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            cu_seqlens_k_cpu=cu_seqlens_k_cpu,
            cu_seqlens_q_gpu=cu_seqlens_q_cpu.to(device, non_blocking=True),
            indices=indices,
            last_page_len_cpu=self._get_ones_cpu(padded_size),
            num_qo_heads=self.qo_head_local,
            num_kv_heads=self.kv_head_local,
            head_dim=self.config.head_dim,
            page_size=1,
            pos_encoding_mode="NONE",
            seq_lens_cpu=seq_lens_cpu,
            dtype=self.kvcache.dtype,
            wrappers=list(self.decode_wrappers if batch.is_decode else self.prefill_wrappers),
            swa_out_cache_loc=swa_out_cache_loc,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        capture = FICaptureData.create(max_bs, max_seq_len, self.kvcache.device)
        capture.page_table = capture.page_table.view(-1)  # use 1D as ragged indices
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)
        self.capture_indices = []
        self.capture_indptr = []
        if self.use_sliding_window_kv_pool:
            self.cuda_graph_swa_out_cache_loc = torch.zeros(
                max_bs, dtype=torch.int32, device=self.device
            )
        for window_left in self.window_lefts:
            if window_left < 0:
                self.capture_indices.append(capture.indices)
                self.capture_indptr.append(capture.cu_seqlens_k)
            else:
                window_indices = max_bs * min(max_seq_len, window_left + 1)
                self.capture_indices.append(
                    torch.zeros(window_indices, dtype=torch.int32, device=self.device)
                )
                self.capture_indptr.append(capture.cu_seqlens_k.clone())

    @cached_property
    def use_tensor_cores(self) -> bool:
        if (overriden_value := ENV.FLASHINFER_USE_TENSOR_CORES.value) is not None:
            logger.warning(f"Overriding FlashInfer tensor core usage to {overriden_value}")
            return overriden_value
        GQA = self.config.num_qo_heads // self.config.num_kv_heads
        return GQA >= 4

    def prepare_for_capture(self, batch: ForwardBatch) -> None:

        bs = batch.size
        assert bs in self.capture_bs and self.capture
        if bs not in self.graph_wrappers:
            self.graph_wrappers[bs] = [
                self._create_graph_wrapper(bs, idx) for idx in range(self.num_wrappers)
            ]
        self.prepare_metadata(batch)
        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        metadata.wrappers = list(self.graph_wrappers[bs])
        self._initialize_metadata_once(metadata)

    def _create_graph_wrapper(
        self, bs: int, idx: int
    ) -> CUDAGraphBatchDecodeWithPagedKVCacheWrapper:
        from flashinfer import CUDAGraphBatchDecodeWithPagedKVCacheWrapper

        assert self.capture is not None
        wrapper = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            use_tensor_cores=self.use_tensor_cores,
            indptr_buffer=self.capture_indptr[idx][: bs + 1],
            indices_buffer=self.capture_indices[idx],
            last_page_len_buffer=self.capture.one_tensor[:bs],
        )
        wrapper._backend = "fa2"
        # Each wrapper index keeps its own plan buffer, shared with its eager wrappers.
        wrapper._int_workspace_buffer = self.prefill_wrappers[idx]._int_workspace_buffer
        return wrapper

    def prepare_for_replay(self, batch: ForwardBatch) -> None:
        self.prepare_metadata(batch)
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FIMetadata) and not metadata.initialized
        assert self.capture is not None and bs in self.capture_bs
        metadata.wrappers = list(self.graph_wrappers[bs])
        self._initialize_metadata_once(metadata)
