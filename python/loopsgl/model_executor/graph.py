from __future__ import annotations

import functools
import gc
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import torch
from tqdm import tqdm

from loopsgl.core import ForwardBatch, Req, get_global_ctx
from loopsgl.distributed import get_tp_info
from loopsgl.layers.logits_processor import LogitsProcessorOutput
from loopsgl.utils import init_logger

if TYPE_CHECKING:
    from loopsgl.attention import BaseAttnBackend
    from loopsgl.models import BaseLLMModel

logger = init_logger(__name__)


@functools.cache
def _get_small_field_copy() -> tuple[Any, Any]:
    try:
        from sglang.kernels.ops.memory.small_field_copy import (
            cached_small_field_copy,
            small_field_copy_available,
        )

        return cached_small_field_copy, small_field_copy_available
    except ImportError:
        return None, None


def copy_fields(dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> None:
    """Copy small graph inputs in one launch, as SGLang's _grouped_foreach_copy_."""
    cached_small_field_copy, _ = _get_small_field_copy()
    if cached_small_field_copy is None or not cached_small_field_copy(dsts, srcs):
        torch._foreach_copy_(dsts, srcs)


@dataclass
class GraphCaptureBuffer:
    req_pool_indices: torch.Tensor
    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    logits: torch.Tensor
    loop_counts: torch.Tensor
    max_request_loops: int | None

    @classmethod
    def init(
        cls, bs: int, vocab_size: int, device: torch.device, max_request_loops: int | None = None
    ) -> GraphCaptureBuffer:
        _, small_field_copy_available = _get_small_field_copy()
        if small_field_copy_available is not None:
            small_field_copy_available()  # Builds the kernel before serving
        return GraphCaptureBuffer(
            req_pool_indices=torch.zeros(bs, dtype=torch.int32, device=device),
            input_ids=torch.zeros(bs, dtype=torch.int32, device=device),
            out_loc=torch.zeros(bs, dtype=torch.int32, device=device),
            positions=torch.zeros(bs, dtype=torch.int32, device=device),
            logits=torch.empty(bs, vocab_size, dtype=torch.float32, device=device),
            loop_counts=torch.ones(bs, dtype=torch.int32, device=device),
            max_request_loops=max_request_loops,
        )

    def set_batch(self, batch: ForwardBatch) -> None:
        _slice = slice(batch.padded_size)
        batch.input_ids = self.input_ids[_slice]
        batch.out_loc = self.out_loc[_slice]
        batch.positions = self.positions[_slice]
        batch.next_token_logits_buffer = self.logits[_slice]

    def copy_from(self, batch: ForwardBatch) -> None:
        _slice = slice(batch.padded_size)
        dsts = [
            self.req_pool_indices[_slice],
            self.input_ids[_slice],
            self.out_loc[_slice],
            self.positions[_slice],
        ]
        srcs = [batch.req_pool_indices, batch.input_ids, batch.out_loc, batch.positions]
        if batch.loop_counts is not None:
            dsts.append(self.loop_counts[_slice])
            srcs.append(batch.loop_counts)
        copy_fields(dsts, srcs)
        if batch.loop_counts is None:
            self.copy_loop_counts(batch)

    def copy_loop_counts(self, batch: ForwardBatch) -> None:
        _slice = slice(batch.padded_size)
        if batch.loop_counts is not None:
            self.loop_counts[_slice] = batch.loop_counts
        elif self.max_request_loops is not None:
            self.loop_counts[_slice] = self.max_request_loops


def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> List[int]:
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        if free_memory_gb > 80:  # H200
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160

    if cuda_graph_max_bs < 1:
        return []

    return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))


def mem_GB(size: int) -> str:
    return f"{size / (1024**3):.2f} GiB"


def get_free_memory(device: torch.device) -> int:
    return torch.cuda.mem_get_info(device)[0]


class GraphRunner:
    def __init__(
        self,
        stream: torch.cuda.Stream,
        device: torch.device,
        model: BaseLLMModel,
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: List[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        dummy_req: Req,
        pool: tuple[int, int],
    ) -> None:
        cuda_graph_bs = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
        )
        self.attn_backend = attn_backend
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0
        self.graph_bs_list = sorted(cuda_graph_bs)
        self.dummy_req = dummy_req
        self.pool = pool
        self.stream = stream
        self.device = device
        self.padding_req_pool_indices = torch.full(
            (self.max_graph_bs,), dummy_req.kv.req_pool_idx, dtype=torch.int32, device=device
        )
        self.padding_seq_lens = torch.ones(self.max_graph_bs, dtype=torch.int32, device=device)
        self._capture_graphs(max_seq_len, model)

    def _capture_graphs(self, max_seq_len: int, model: BaseLLMModel):
        # The key is the batch size, and for models that take a loop count per request also the
        # largest loop count of the batch.
        self.graph_map: Dict[Tuple[int, int | None], torch.cuda.CUDAGraph] = {}
        if self.max_graph_bs == 0:
            return logger.info_rank0("CUDA graph is disabled.")

        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        logger.info_rank0(f"Start capturing CUDA graphs with sizes: {self.graph_bs_list}")
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory before capturing CUDA graphs: {mem_GB(free_memory)}")

        max_loops = model.max_request_loops
        self.buffer = GraphCaptureBuffer.init(
            self.max_graph_bs, model.logits_processor.vocab_size, self.device, max_loops
        )
        loop_variants = [None] if max_loops is None else range(max_loops, 0, -1)

        pbar = tqdm(
            list(product(loop_variants, sorted(self.graph_bs_list, reverse=True))),
            desc="Preparing for capturing CUDA graphs...",
            unit="batch",
            disable=not get_tp_info().is_primary(),  # disable for non-primary ranks
        )
        for num_loops, bs in pbar:
            free_memory = get_free_memory(self.device)
            loops = "" if num_loops is None else f"loops = {num_loops} | "
            pbar.desc = f"Capturing graphs: bs = {bs:<3} | {loops}avail_mem = {mem_GB(free_memory)}"
            pbar.refresh()
            graph = torch.cuda.CUDAGraph()
            batch = ForwardBatch(
                size=bs,
                phase="decode",
                req_pool_indices=self.padding_req_pool_indices[:bs],
                seq_lens=self.padding_seq_lens[:bs],
                extend_lens=self.padding_seq_lens[:bs],
                seq_lens_cpu=(1,) * bs,
                extend_lens_cpu=(1,) * bs,
                loop_counts=None if num_loops is None else self.buffer.loop_counts[:bs],
                loop_counts_cpu=None if num_loops is None else (num_loops,) * bs,
            )
            self.buffer.set_batch(batch)
            self.attn_backend.prepare_for_capture(batch)
            # Only the graph reads these rows from its input buffer.
            batch.req_pool_indices = self.buffer.req_pool_indices[:bs]
            batch.req_pool_indices.copy_(self.padding_req_pool_indices[:bs])
            with get_global_ctx().forward_batch(batch):
                self._run_once(model, batch)
                with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                    self._run_once(model, batch)
            self.graph_map[bs, num_loops] = graph

        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory after capturing CUDA graphs: {mem_GB(free_memory)}")

    def _run_once(self, model: BaseLLMModel, batch: ForwardBatch) -> None:
        self.attn_backend.init_forward_metadata_in_graph(batch)
        logits = model.forward().next_token_logits
        assert logits is batch.next_token_logits_buffer, "The logits must be in the graph's buffer"

    def can_use_cuda_graph(self, batch: ForwardBatch) -> bool:
        return batch.is_decode and batch.size <= self.max_graph_bs

    def graph_key(self, batch: ForwardBatch) -> Tuple[int, int | None]:
        num_loops = batch.num_loops
        return batch.padded_size, self.buffer.max_request_loops if num_loops is None else num_loops

    def replay(self, batch: ForwardBatch) -> LogitsProcessorOutput:
        assert self.can_use_cuda_graph(batch)
        self.buffer.copy_from(batch)
        g = self.graph_map[self.graph_key(batch)]
        self.attn_backend.prepare_for_replay(batch)
        batch.record_metadata_ready()
        g.replay()
        return LogitsProcessorOutput(next_token_logits=self.buffer.logits[: batch.size])

    def pad_batch(self, batch: ForwardBatch) -> None:
        padded_size = (  # choose the first available batch size
            next(bs for bs in self.graph_bs_list if bs >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        padding = padded_size - batch.size
        if padding:
            batch.req_pool_indices = torch.cat(
                [batch.req_pool_indices, self.padding_req_pool_indices[:padding]]
            )
            batch.seq_lens = torch.cat([batch.seq_lens, self.padding_seq_lens[:padding]])
            batch.extend_lens = torch.cat([batch.extend_lens, self.padding_seq_lens[:padding]])
            batch.seq_lens_cpu += (1,) * padding
            batch.extend_lens_cpu += (1,) * padding
            if batch.loop_counts is not None:
                batch.loop_counts = torch.cat([batch.loop_counts, self.padding_seq_lens[:padding]])
                batch.loop_counts_cpu += (1,) * padding

    # NOTE: This must be called before freeing NCCL resources to prevent program hang
    def destroy_cuda_graphs(self) -> None:
        del self.graph_map
        gc.collect()
