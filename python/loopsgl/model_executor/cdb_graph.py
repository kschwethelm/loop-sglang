from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import torch
from tqdm import tqdm

from loopsgl.core import ForwardBatch, get_global_ctx
from loopsgl.distributed import get_tp_info
from loopsgl.layers.logits_processor import LogitsProcessorOutput
from loopsgl.models import BaseLLMModel
from loopsgl.utils import init_logger

from .graph import GraphCaptureBuffer, GraphRunner, copy_fields

if TYPE_CHECKING:
    from .cdb_model_runner import CDBModelRunner

logger = init_logger(__name__)
Phase = Literal["prelude", "core", "coda", "coda_prelude"]


class CDBGraphRunner(GraphRunner):
    """Capture phase graphs with gathered state and persistent scatter outputs."""

    def __init__(self, *, model_runner: CDBModelRunner, **kwargs: Any) -> None:
        self.model_runner = model_runner
        super().__init__(**kwargs)

    def _capture_graphs(self, max_seq_len: int, model: BaseLLMModel) -> None:
        self.graph_map: dict[tuple[Phase, int], torch.cuda.CUDAGraph] = {}
        if not self.max_graph_bs:
            logger.info_rank0("CDB CUDA graphs are disabled")
            return
        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)
        max_loops = model.max_request_loops
        self.buffer = GraphCaptureBuffer.init(
            self.max_graph_bs, model.logits_processor.vocab_size, self.device, max_loops
        )
        self.next_tokens = torch.empty(self.max_graph_bs, dtype=torch.int32, device=self.device)
        self.slots = self.model_runner.padding_state_slots[: self.max_graph_bs].clone()
        self.depths = torch.zeros(self.max_graph_bs, dtype=torch.int32, device=self.device)
        self.gates = (
            torch.empty(self.max_graph_bs, dtype=torch.bool, device=self.device)
            if self.model_runner.model.model.loop_params.exit_threshold is not None
            else None
        )
        torch.cuda.synchronize(self.device)
        for size in tqdm(
            reversed(self.graph_bs_list),
            total=len(self.graph_bs_list),
            desc="Capturing CDB decode graphs",
            unit="batch",
            disable=not get_tp_info().is_primary(),
        ):
            batch = ForwardBatch(
                size=size,
                phase="decode",
                req_pool_indices=self.padding_req_pool_indices[:size],
                seq_lens=self.padding_seq_lens[:size],
                extend_lens=self.padding_seq_lens[:size],
                seq_lens_cpu=(1,) * size,
                extend_lens_cpu=(1,) * size,
                loop_counts=None if max_loops is None else self.buffer.loop_counts[:size],
                loop_counts_cpu=None if max_loops is None else (1,) * size,
            )
            self.buffer.set_batch(batch)
            phases: list[Phase] = ["prelude", "core", "coda"]
            if self.model_runner.supports_fused_boundary():
                phases.append("coda_prelude")
            for phase in phases:
                model_phase = "coda" if phase == "coda_prelude" else phase
                if self.model_runner.model.model.phase_uses_attention(model_phase):
                    self.attn_backend.prepare_for_capture(batch)
                # The fused boundary only takes the argmax.
                batch.logits_in_lm_head_dtype = phase == "coda_prelude"
                graph = torch.cuda.CUDAGraph()
                with get_global_ctx().forward_batch(batch):
                    self._run_phase(phase, size)
                    with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                        self._run_phase(phase, size)
                self.graph_map[phase, size] = graph
        logger.info_rank0(f"Captured CDB phase graphs for sizes: {self.graph_bs_list}")

    def _run_phase(self, phase: Phase, size: int) -> None:
        model_phase = "coda" if phase == "coda_prelude" else phase
        output = self.model_runner._execute_phase(
            model_phase, self.slots[:size], self.depths[:size]
        )
        if phase == "core" and output is not None:
            assert self.gates is not None and isinstance(output, torch.Tensor)
            self.gates[:size].copy_(output)
        elif phase == "coda_prelude":
            assert isinstance(output, LogitsProcessorOutput)
            self.model_runner._write_greedy_prelude(
                output.next_token_logits, self.slots[:size], self.next_tokens[:size]
            )
        elif phase == "coda":
            assert isinstance(output, LogitsProcessorOutput)
            assert output.next_token_logits.data_ptr() == self.buffer.logits.data_ptr()

    def replay_phase(
        self,
        phase: Phase,
        batch: ForwardBatch,
        slots: torch.Tensor,
        depths: torch.Tensor,
    ) -> torch.Tensor | LogitsProcessorOutput | None:
        if not self.can_use_cuda_graph(batch):
            raise ValueError("Phase batch cannot use a captured graph")
        size = batch.padded_size
        if size not in self.graph_bs_list:
            raise ValueError("Phase batch must be padded before preparing its inputs")
        # Recurrent core and coda consume persistent state instead of token IDs.
        if phase == "prelude":
            self.buffer.input_ids[:size].copy_(batch.input_ids)
        model_phase = "coda" if phase == "coda_prelude" else phase
        uses_attention = self.model_runner.model.model.phase_uses_attention(model_phase)
        if uses_attention:
            copy_fields(
                [self.buffer.positions[:size], self.buffer.out_loc[:size]],
                [batch.positions, batch.out_loc],
            )
        if phase != "prelude":
            self.buffer.copy_loop_counts(batch)
        self.slots[: batch.size].copy_(slots)
        if phase == "core":
            self.depths[: batch.size].copy_(depths)
        padding = size - batch.size
        if padding:
            self.slots[batch.size : size].copy_(self.model_runner.padding_state_slots[:padding])
            if phase == "core":
                self.depths[batch.size : size].zero_()
        if uses_attention:
            self.attn_backend.prepare_for_replay(batch)
        batch.record_metadata_ready()
        self.graph_map[phase, size].replay()
        if phase == "core":
            return None if self.gates is None else self.gates[: batch.size]
        if phase == "coda_prelude":
            return self.next_tokens[: batch.size]
        if phase == "coda":
            return LogitsProcessorOutput(next_token_logits=self.buffer.logits[: batch.size])
        return None

    def replay(self, batch: ForwardBatch) -> LogitsProcessorOutput:
        raise RuntimeError("CDB decode requires an explicit model phase")
