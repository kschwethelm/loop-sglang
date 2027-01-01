"""Buffers and CUDA graphs of the C++ loop scheduler."""

from __future__ import annotations

import functools
from enum import IntEnum
from functools import partial
from typing import TYPE_CHECKING, Callable, NamedTuple, Sequence

import numpy as np
import torch

from loopsgl.core import ForwardBatch, get_global_ctx
from loopsgl.kernel.batch import prepare_batch_inputs
from loopsgl.kernel.utils import load_aot
from loopsgl.kvcache.last_exited import LastExitedKVCache
from loopsgl.layers.logits_processor import LogitsProcessorOutput

from .sample import argmax, make_device_tensor, sample_with_random

if TYPE_CHECKING:
    from tvm_ffi import Module

    from loopsgl.core import Req

    from .cdb_model_runner import CDBModelRunner


@functools.cache
def _load_module() -> Module:
    return load_aot(
        "loop_scheduler",
        cpp_files=["loop_scheduler.cpp"],
        extra_ldflags=["-l:libcuda.so.1", "-lpthread"],
    )


class LoopToken(NamedTuple):
    """One token in flight, with the fields of Token in loop_scheduler.cpp."""

    uid: int
    row: int
    seq_len: int
    depth: int
    remaining: int
    capacity: int
    replay_depth: int  # address of its recorded exit depth, or 0
    exit_requested: bool
    in_coda: bool
    samples: bool


class LoopResult(NamedTuple):
    """One generated token, with the fields of Result in loop_scheduler.cpp."""

    uid: int
    next_token: int
    depth: int


class Turn(IntEnum):
    """Why the C++ thread waits for Python, with the values of Turn in loop_scheduler.cpp."""

    NONE = 0
    ADMIT = 1
    PAGES = 2


class LoopScheduler:
    """Plan and launch core and coda graphs on a C++ thread.

    The graphs derive their whole input from a small device buffer, so that a stage takes one
    upload, one launch, and one download. The methods that change tokens or pages require a turn or
    a paused scheduler.
    """

    def __init__(
        self,
        runner: CDBModelRunner,
        token_pool: torch.Tensor,
        page_size: int,
        min_coda_batch_size: int,
        *,
        lookahead: bool,
    ) -> None:
        self.runner = runner
        self.graph_runner = runner.graph_runner
        self.page_table = runner.page_table
        self.token_pool = token_pool
        self.max_bs = self.graph_runner.max_graph_bs
        self.loop_steps = runner.model.model.loop_steps
        kv_cache = runner.kv_cache
        self.version_pool = kv_cache if isinstance(kv_cache, LastExitedKVCache) else None

        # Up to four stages can be in flight.
        host = partial(torch.zeros, dtype=torch.int32, pin_memory=True)
        device = partial(torch.zeros, dtype=torch.int32, device=runner.device)
        # State slot, sequence length, depth, request row, whether a successor follows, the index
        # of its new page among the lent ones, and a random number or -1 for greedy decoding.
        self.inputs_host = host((4, 7, self.max_bs))
        self.inputs = device((2, 7, self.max_bs))
        # The exit signals of a core step and the next tokens of a coda.
        self.outputs_host, self.outputs = host((4, self.max_bs)), device(self.max_bs)
        self.stage_done = host(1)
        self.pages = device(runner.num_pages)
        self.page_offsets = torch.arange(page_size, device=runner.device)
        # Temperature, top-k, and top-p of each request row.
        self.filters = torch.ones((3, len(self.page_table)), device=runner.device)
        self.graphs = self._capture_graphs()

        graphs = np.array(
            [
                (size, *(graph.raw_cuda_graph_exec() for graph in graphs))
                for size, *graphs in self.graphs
            ],
            dtype=np.int64,
        )
        config = np.array(
            [
                runner.stream.cuda_stream,
                self.inputs_host.data_ptr(),
                self.inputs.data_ptr(),
                self.outputs_host.data_ptr(),
                self.outputs.data_ptr(),
                self.stage_done.data_ptr(),
                self.max_bs,
                runner.padding_state_start,
                self.graph_runner.dummy_req.kv.req_pool_idx,
                self.loop_steps,
                min_coda_batch_size,
                lookahead,
                page_size,
                torch.initial_seed(),
                graphs.ctypes.data,
                len(graphs),
            ],
            dtype=np.int64,
        )
        self.module = _load_module()
        self.handle = self.module.create(config.ctypes.data)
        self._results = np.empty((self.max_bs, len(LoopResult._fields)), dtype=np.int64)
        self._tokens = np.empty((self.max_bs, len(LoopToken._fields)), dtype=np.int64)
        # Requests a turn before the next core step.
        self.request_turn = partial(self.module.request_turn, self.handle)
        # Waits for the last coda, whose results poll() then returns.
        self.publish = partial(self.module.publish, self.handle)
        self.pause = partial(self.module.pause, self.handle)
        self.ack = partial(self.module.ack, self.handle)
        self.drop = partial(self.module.drop, self.handle)
        self.end_turn = partial(self.module.end_turn, self.handle)
        # Ends the loan and returns how many pages were used.
        self.return_pages = partial(self.module.return_pages, self.handle)
        self.needed_pages = partial(self.module.needed_pages, self.handle)

    def start(self, tokens: Sequence[LoopToken]) -> None:
        rows = np.array(tokens, dtype=np.int64)
        self.module.start(self.handle, rows.ctypes.data, len(rows))

    def add(self, tokens: Sequence[LoopToken]) -> None:
        rows = np.array(tokens, dtype=np.int64)
        self.module.add(self.handle, rows.ctypes.data, len(rows))

    def set_filters(self, reqs: Sequence[Req]) -> None:
        """Write the sampling parameters of requests to their rows."""
        rows = [req.kv.req_pool_idx for req in reqs]
        filters = [self.runner.sampler.get_filters(req.sampling_params) for req in reqs]
        device = self.filters.device
        self.filters[:, make_device_tensor(rows, torch.int64, device)] = make_device_tensor(
            list(zip(*filters)), torch.float32, device
        )

    def lend(self, pages: torch.Tensor) -> None:
        """Let successors take pages, given by their first KV location."""
        self.pages[: len(pages)].copy_(pages)
        self.module.lend(self.handle, len(pages))

    @property
    def running(self) -> bool:
        return self.module.running(self.handle)

    @property
    def turn(self) -> Turn:
        return Turn(self.module.turn(self.handle))

    def poll(self) -> list[LoopResult]:
        """Return the oldest unread coda batch, which holds at most one token per request."""
        n = self.module.poll(self.handle, self._results.ctypes.data)
        return [LoopResult(*row) for row in self._results[:n].tolist()]

    def tokens(self) -> list[LoopToken]:
        """Return the tokens in flight."""
        n = self.module.tokens(self.handle, self._tokens.ctypes.data)
        return [LoopToken(*row) for row in self._tokens[:n].tolist()]

    def unpublished(self) -> list[LoopToken]:
        """Return the tokens of the last coda if its results have not been published."""
        n = self.module.unpublished(self.handle, self._tokens.ctypes.data)
        return [LoopToken(*row) for row in self._tokens[:n].tolist()]

    def shutdown(self) -> None:
        self.module.destroy(self.handle)
        self.graphs.clear()

    def _capture_graphs(self) -> list[tuple[int, *tuple[torch.cuda.CUDAGraph, ...]]]:
        # Padding rows use the dummy request, and at full depth they have no KV versions to release.
        self.inputs[:, 0] = self.runner.padding_state_slots[: self.max_bs]
        self.inputs[:, 1] = 1
        self.inputs[1, 2] = self.loop_steps
        self.inputs[:, 3] = self.graph_runner.padding_req_pool_indices
        self.inputs[:, 5] = -1
        runs = self._run_core, self._run_coda, partial(self._run_coda, sample=True)
        if self.version_pool is not None:
            self.version_pool.completed_depth[0] = self.loop_steps
        stream = self.runner.stream
        stream.wait_stream(torch.cuda.current_stream())
        pool = next(iter(self.graph_runner.graph_map.values())).pool()

        def capture(run: Callable[[int], None], size: int) -> torch.cuda.CUDAGraph:
            graph = torch.cuda.CUDAGraph()
            run(size)
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                run(size)
            return graph

        rng_state = torch.cuda.get_rng_state(self.runner.device)
        with torch.cuda.stream(stream):
            graphs = [
                (size, *(capture(run, size) for run in runs))
                for size in reversed(self.graph_runner.graph_bs_list)
            ]
        stream.synchronize()
        if not torch.equal(torch.cuda.get_rng_state(self.runner.device), rng_state):
            # Only PyTorch's own replay advances the random state of a graph.
            raise ValueError("The C++ scheduler requires a deterministic initial loop state.")
        return graphs[::-1]

    def _forward_batch(self, rows: torch.Tensor, seq_lens: torch.Tensor) -> ForwardBatch:
        size = len(rows)
        return ForwardBatch(
            size=size,
            phase="decode",
            req_pool_indices=rows,
            seq_lens=seq_lens,
            extend_lens=self.graph_runner.padding_seq_lens[:size],
            # The host knows no lengths at capture, so the graphs copy whole page-table rows.
            seq_lens_cpu=(self.runner.max_seq_len,) * size,
            extend_lens_cpu=(1,) * size,
        )

    def _prepare_attention(self, batch: ForwardBatch) -> None:
        prepare_batch_inputs(batch, self.page_table)
        self.graph_runner.attn_backend.prepare_for_replay(batch)

    def _run_core(self, size: int) -> None:
        slots, seq_lens, depths, rows, *_ = self.inputs[0, :, :size]
        batch = self._forward_batch(rows, seq_lens)
        self._prepare_attention(batch)
        with get_global_ctx().forward_batch(batch):
            exits = self.runner._execute_phase("core", slots.long(), depths)
        assert exits is not None
        self.outputs[:size].copy_(exits)

    def _run_coda(self, size: int, *, sample: bool = False) -> None:
        """Generate the next tokens and run the prelude of their successors."""
        slots, seq_lens, depths, rows, has_successor, pages, random = self.inputs[1, :, :size]
        slots, next_tokens = slots.long(), self.outputs[:size]
        model = self.runner.model.model
        batch = self._forward_batch(rows, seq_lens)
        batch.logits_in_lm_head_dtype = not sample
        if self.version_pool is not None:
            handles = self.page_table[rows.long(), seq_lens.long() - 1]
            self.version_pool.alias_on_device(handles, depths)
        if model.phase_uses_attention("coda"):
            self._prepare_attention(batch)
        with get_global_ctx().forward_batch(batch):
            output = self.runner._execute_phase("coda", slots, depths)
        assert isinstance(output, LogitsProcessorOutput)
        logits = output.next_token_logits
        if sample:
            # FlashInfer requires contiguous parameters.
            temperatures, top_k, top_p = self.filters[:, rows.long()]
            sampled = sample_with_random(logits.float(), temperatures, top_k.int(), top_p, random)
            next_tokens.copy_(torch.where(random < 0, argmax(logits), sampled))
        self._assign_pages(rows.long(), seq_lens.long(), pages)
        if model.phase_uses_attention("prelude"):
            if not sample:
                next_tokens.copy_(argmax(logits))
            # The last token of a request has no KV location, so its row uses the dummy request.
            has_successor = has_successor.bool()
            batch = self._forward_batch(
                torch.where(has_successor, rows, self.graph_runner.padding_req_pool_indices[:size]),
                torch.where(has_successor, seq_lens + 1, 1),
            )
            self._prepare_attention(batch)
            with get_global_ctx().forward_batch(batch):
                self.runner._write_prelude_state(next_tokens, slots)
        elif sample:
            self.runner._write_prelude_state(next_tokens, slots)
        else:
            self.runner._write_greedy_prelude(logits, slots, next_tokens)
        self.token_pool[rows.long(), seq_lens.long()] = next_tokens

    def _assign_pages(
        self, rows: torch.Tensor, seq_lens: torch.Tensor, pages: torch.Tensor
    ) -> None:
        """Write the new page of each successor to the page table."""
        has_page = pages >= 0
        starts = self.pages[pages.clamp(min=0).long()]
        if self.version_pool is not None:
            self.version_pool.reserve_on_device(torch.where(has_page, starts, 0))
        positions = seq_lens.unsqueeze(1) + self.page_offsets
        # Rows without a new page keep their entries.
        positions = positions.clamp(max=self.page_table.shape[1] - 1)
        rows = rows.unsqueeze(1)
        locations = starts.unsqueeze(1) + self.page_offsets
        self.page_table[rows, positions] = torch.where(
            has_page.unsqueeze(1), locations, self.page_table[rows, positions]
        ).int()
