# Adapted from SGLang's layers/logits_processor.py and logprob_processor.py.
# Copyright 2023-2026 SGLang Team. Licensed under Apache-2.0.
# See LICENSES/sglang.txt.
# Global context: the forward batch carries the logits metadata and the graphs' logits buffer.
# Removed features: hidden-state outputs, scoring at positions, diffusion models, data-parallel
# attention, vocabulary shards, LoRA and quantized heads.

from __future__ import annotations

import functools
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from loopsgl.distributed import DistributedCommunicator
from loopsgl.utils import nvtx_annotate

from .logprob_processor import compute_token_logprobs


@functools.cache
def _get_softcap_kernels() -> tuple[Any, Any]:
    # Lazy import: sglang.kernels initializes CUDA on import, before ModelRunner sets the device.
    try:
        from sglang.kernels.ops.activation.softcap import (
            cast_to_float32_logits,
            softcap_inplace_logits,
        )

        return cast_to_float32_logits, softcap_inplace_logits
    except ImportError:
        return None, None


if TYPE_CHECKING:
    from loopsgl.core import ForwardBatch
    from loopsgl.layers.vocab_parallel_embedding import ParallelLMHead


@dataclass(frozen=True)
class LogitsMetadata:
    return_logprob_rows_cpu: tuple[bool, ...]
    top_logprobs_nums: tuple[int, ...]
    extend_seq_lens_cpu: tuple[int, ...]
    extend_logprob_start_lens_cpu: tuple[int, ...]
    input_logprob_offsets_cpu: tuple[int, ...]
    output_positions_cpu: tuple[int, ...]
    prompt_lens_cpu: tuple[int, ...]
    input_ids_cpu: tuple[tuple[int, ...], ...]

    @property
    def has_input_logprobs(self) -> bool:
        return any(
            enabled and start < length
            for enabled, start, length in zip(
                self.return_logprob_rows_cpu,
                self.extend_logprob_start_lens_cpu,
                self.extend_seq_lens_cpu,
            )
        )


@dataclass
class LogitsProcessorOutput:
    next_token_logits: torch.Tensor | None = None
    next_token_logprobs: torch.Tensor | None = None
    input_token_logprobs: torch.Tensor | None = None
    next_token_top_logprobs_val: torch.Tensor | None = None
    next_token_top_logprobs_idx: torch.Tensor | None = None
    input_top_logprobs_val: torch.Tensor | None = None
    input_top_logprobs_idx: torch.Tensor | None = None

    def copy_to_cpu(self) -> LogitsProcessorOutput:
        """Copy only compact scores on the current stream before its result event."""
        result = LogitsProcessorOutput()
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name != "next_token_logits" and value is not None:
                host = torch.empty_like(value, device="cpu", pin_memory=True)
                host.copy_(value, non_blocking=True)
                if value.is_cuda:
                    value.record_stream(torch.cuda.current_stream(value.device))
                setattr(result, item.name, host)
        return result


class LogitsProcessor(nn.Module):
    """Compute the logits of the next tokens, and the log-probabilities of prompt tokens.

    Config: a model config that sets enable_lm_head_output_fp32 or final_logit_softcapping gets
    FP32 products or soft-capped logits, as in SGLang.
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.vocab_size: int = config.vocab_size
        # Columns at [valid_vocab_size:] are padding, masked to -inf.
        self.valid_vocab_size: int | None = None
        self.use_fp32_lm_head_output = getattr(config, "enable_lm_head_output_fp32", False)
        self.final_logit_softcapping: float | None = getattr(
            config, "final_logit_softcapping", None
        )
        self._comm = DistributedCommunicator()

    @nvtx_annotate("LogitsProcessor")
    def forward(
        self,
        input_ids: torch.Tensor | None,
        hidden_states: torch.Tensor,
        lm_head: ParallelLMHead,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        # Get the last hidden states and last logits for the next token prediction
        if forward_batch.is_prefill:
            last_index = forward_batch.attn_metadata.get_last_indices(forward_batch.size)
            pruned_states = hidden_states[last_index]
        else:
            pruned_states = hidden_states
        output = LogitsProcessorOutput(
            next_token_logits=self._get_logits(pruned_states, lm_head, forward_batch)
        )
        metadata = forward_batch.logits_metadata
        if forward_batch.is_prefill and metadata is not None and metadata.has_input_logprobs:
            self._write_input_logprobs(output, hidden_states, lm_head, forward_batch, metadata)
        return output

    def _write_input_logprobs(
        self,
        output: LogitsProcessorOutput,
        hidden_states: torch.Tensor,
        lm_head: ParallelLMHead,
        forward_batch: ForwardBatch,
        metadata: LogitsMetadata,
    ) -> None:
        """Score the prompt tokens in bounded groups after the complete prefill."""
        predictors: list[int] = []
        targets: list[int] = []
        cursor = 0
        for enabled, length, start, ids in zip(
            metadata.return_logprob_rows_cpu,
            metadata.extend_seq_lens_cpu,
            metadata.extend_logprob_start_lens_cpu,
            metadata.input_ids_cpu,
        ):
            if enabled:
                predictors.extend(range(cursor + start, cursor + length - 1))
                targets.extend(ids[start + 1 :])
            cursor += length
        device = hidden_states.device
        top_count = max(metadata.top_logprobs_nums, default=0)
        output.input_token_logprobs = hidden_states.new_empty(len(targets), dtype=torch.float32)
        if top_count:
            output.input_top_logprobs_val = hidden_states.new_empty(
                (len(targets), top_count), dtype=torch.float32
            )
            output.input_top_logprobs_idx = torch.empty(
                (len(targets), top_count), dtype=torch.int64, device=device
            )
        for start in range(0, len(targets), 2048):
            stop = min(start + 2048, len(targets))
            rows = torch.tensor(
                predictors[start:stop], dtype=torch.int64, pin_memory=hidden_states.is_cuda
            ).to(device, non_blocking=True)
            ids = torch.tensor(
                targets[start:stop], dtype=torch.int64, pin_memory=hidden_states.is_cuda
            ).to(device, non_blocking=True)
            logits = self._get_logits(
                hidden_states[rows], lm_head, forward_batch, use_logits_buffer=False
            )
            scores, values, indices = compute_token_logprobs(logits, ids, top_count)
            output.input_token_logprobs[start:stop] = scores
            if values is not None:
                output.input_top_logprobs_val[start:stop] = values
                output.input_top_logprobs_idx[start:stop] = indices

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: ParallelLMHead,
        forward_batch: ForwardBatch,
        use_logits_buffer: bool = True,
    ) -> torch.Tensor:
        """Get logits from hidden_states."""
        logits_buffer = forward_batch.next_token_logits_buffer if use_logits_buffer else None
        # Softcapping writes fp32; the tensor-parallel gather is not supported.
        keeps_lm_head_dtype = (
            forward_batch.logits_in_lm_head_dtype
            and not self.final_logit_softcapping
            and lm_head.tp_size == 1
        )
        logits = self._compute_lm_head(
            hidden_states,
            lm_head,
            out=None if keeps_lm_head_dtype or lm_head.tp_size > 1 else logits_buffer,
        )
        if lm_head.tp_size > 1:
            logits = self._gather_tp_logits(logits, lm_head.tp_size)
        if keeps_lm_head_dtype:
            return self._mask_invalid_vocab_columns(logits[:, : self.vocab_size]).contiguous()
        return self._finish_logits(logits, logits_buffer)

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: ParallelLMHead,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project onto this rank's vocabulary shard, into out if its layout fits the product."""
        if lm_head.bias is not None:
            return F.linear(hidden_states, lm_head.weight, lm_head.bias)
        if out is not None and out.shape != (hidden_states.shape[0], lm_head.weight.shape[0]):
            out = None
        if self.use_fp32_lm_head_output:
            return torch.mm(hidden_states, lm_head.weight.T, out_dtype=torch.float32, out=out)
        # A shared FP32 buffer must not change the lm_head's output precision.
        if out is not None and out.dtype != lm_head.weight.dtype:
            out = None
        return torch.matmul(hidden_states, lm_head.weight.T, out=out)

    def _gather_tp_logits(self, logits: torch.Tensor, tp_size: int) -> torch.Tensor:
        rows, width = logits.shape
        gathered = self._comm.all_gather(logits)
        if rows == 1:
            return gathered.view(1, -1)
        return gathered.view(tp_size, rows, width).transpose(0, 1).reshape(rows, tp_size * width)

    def _finish_logits(
        self, logits: torch.Tensor, logits_buffer: torch.Tensor | None
    ) -> torch.Tensor:
        """Crop, cast to FP32 and softcap full-vocab logits."""
        logits = self._copy_logits_to_buffer(logits, logits_buffer)
        if self.final_logit_softcapping:
            _, softcap_inplace_logits = _get_softcap_kernels()
            if softcap_inplace_logits is not None and logits.is_cuda:
                softcap_inplace_logits(logits, self.final_logit_softcapping)
            else:
                logits.div_(self.final_logit_softcapping).tanh_().mul_(self.final_logit_softcapping)
        return self._mask_invalid_vocab_columns(logits)

    def _copy_logits_to_buffer(
        self, logits: torch.Tensor, logits_buffer: torch.Tensor | None
    ) -> torch.Tensor:
        """Return contiguous FP32 logits over the vocabulary, in the buffer if there is one."""
        if logits is logits_buffer:
            return logits
        logits = logits[:, : self.vocab_size]
        if logits_buffer is None:
            # Samplers require contiguous logits.
            return logits.float().contiguous()
        if logits.is_cuda and logits.dtype in (torch.float16, torch.bfloat16):
            cast_to_float32_logits, _ = _get_softcap_kernels()
            if cast_to_float32_logits is not None:
                return cast_to_float32_logits(logits, logits_buffer)
        return logits_buffer.copy_(logits)

    def _mask_invalid_vocab_columns(self, logits: torch.Tensor) -> torch.Tensor:
        if self.valid_vocab_size is not None and self.valid_vocab_size < logits.shape[-1]:
            logits[..., self.valid_vocab_size :] = float("-inf")
        return logits
