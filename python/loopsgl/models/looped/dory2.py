# Adapted from vLLM pull request 69214: vllm/model_executor/models/dory2.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSES/vllm.txt.
# Global context: tokens past their loop count keep their K/V in a tensor of the forward pass,
# where vLLM keeps it in a buffer of the attention layer.
# Removed features: per-matrix quantization.

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Literal, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from loopsgl.configs import Dory2Config
from loopsgl.core import get_global_ctx
from loopsgl.kvcache.sconv_pool import GDPStateType, LayerSpan
from loopsgl.layers import AttentionLayer, RMSNorm
from loopsgl.layers.gated_delta_product import GatedDeltaProduct
from loopsgl.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from loopsgl.layers.logits_processor import LogitsProcessor
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from loopsgl.model_loader.weight_utils import default_weight_loader
from loopsgl.utils import add_prefix, nvtx_annotate
from torch import nn

from .base import BaseLoopedForCausalLM, BaseLoopedModel

if TYPE_CHECKING:
    from ..config import ModelConfig


# Every core and coda layer is conditioned on the loop count k of the request and on the loop i.
# The conditioning vectors depend on nothing else, so they are computed once after loading.


def loop_table_row(num_loops: torch.Tensor | int, step: torch.Tensor | int) -> torch.Tensor | int:
    """Row of the conditioning tables for loop step of num_loops loops.

    The coda has step num_loops, so every loop count takes num_loops + 1 rows.
    """
    return (num_loops - 1) * (num_loops + 2) // 2 + step


@dataclass
class Dory2LoopState:
    """The loop counts of the tokens of a forward pass."""

    # One count per token, or a single one for all tokens.
    loop_counts: torch.Tensor | int
    # K/V of each core attention layer in the last loop of each token, for shared KV.
    last_kv: dict[int, torch.Tensor] = field(default_factory=dict)
    # The tokens that run the current loop, or None if all do.
    active: torch.Tensor | None = None
    # Where the core's recurrent states are, if each token is at a loop of its own.
    layer_span: LayerSpan | None = None

    def core_row(self, step: torch.Tensor | int) -> torch.Tensor | int:
        """Rows of the conditioning tables in a core loop. A token past its count takes its last."""
        counts = self.loop_counts
        if isinstance(counts, int) or isinstance(step, torch.Tensor):
            return loop_table_row(counts, step)
        self.active = counts > step
        return loop_table_row(counts, counts.clamp(max=step + 1) - 1)

    def coda_row(self) -> torch.Tensor | int:
        return loop_table_row(self.loop_counts, self.loop_counts)


def _sinusoidal_embedding(value: float, dim: int, like: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    steps = torch.arange(half, device=like.device, dtype=torch.float32)
    args = value * torch.exp(-math.log(100.0) * steps / half) * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)]).to(like.dtype)


class Dory2LoopConditioner(nn.Module):
    """Embed the progress within the loops and the loop count."""

    def __init__(self, cond_dim: int, prefix: str = "") -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = nn.ModuleDict(
            {
                "0": ReplicatedLinear(
                    2 * cond_dim, cond_dim, bias=True, prefix=add_prefix("mlp.0", prefix)
                ),
                "2": ReplicatedLinear(
                    cond_dim, cond_dim, bias=True, prefix=add_prefix("mlp.2", prefix)
                ),
            }
        )

    def forward(self, progress: float, budget: float) -> torch.Tensor:
        like = self.mlp["0"].weight
        embedding = torch.cat(
            [_sinusoidal_embedding(value, self.cond_dim, like) for value in (progress, budget)]
        )
        hidden, _ = self.mlp["0"].forward(embedding)
        output, _ = self.mlp["2"].forward(F.silu(hidden))
        return output


class Dory2LoopConditioning(nn.Module):
    """Scale, shift and correct the input of a layer, and gate its output, per loop."""

    def __init__(self, config: Dory2Config, num_rows: int, prefix: str = "") -> None:
        super().__init__()
        hidden, cond = config.hidden_size, config.loop_conditioning_hidden_size
        rank = config.loop_adapter_rank

        def linear(name: str, input_size: int, output_size: int, bias: bool) -> ReplicatedLinear:
            return ReplicatedLinear(
                input_size, output_size, bias=bias, prefix=add_prefix(name, prefix)
            )

        self.gamma_head = linear("gamma_head", cond, hidden, True)
        self.beta_head = linear("beta_head", cond, hidden, True)
        self.gate_head = linear("gate_head", cond, hidden, True)
        self.adapter_gate = linear("adapter_gate", cond, rank, True)
        self.down_proj = linear("down_proj", hidden, rank, False)
        self.up_proj = linear("up_proj", rank, hidden, False)
        # Scale, shift, output gate and adapter gate share a table, so a step looks up one row.
        self._sections = [hidden, hidden, hidden, rank]
        self.register_buffer("_table", torch.empty(num_rows, sum(self._sections)), persistent=False)

    def fill_tables(self, conds: torch.Tensor) -> None:
        scale, shift, gate, mix = self._table.split(self._sections, dim=-1)
        scale.copy_(1 + self.gamma_head.forward(conds)[0])
        shift.copy_(self.beta_head.forward(conds)[0])
        gate.copy_(1 + self.gate_head.forward(conds)[0])
        mix.copy_(self.adapter_gate.forward(conds)[0])

    def modulate(
        self, x: torch.Tensor, row: torch.Tensor | int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the input of the layer and the gate of its output."""
        scale, shift, gate, mix = self._table[row].split(self._sections, dim=-1)
        x = torch.addcmul(shift, scale, x)
        low_rank, _ = self.down_proj.forward(x)
        correction, _ = self.up_proj.forward(low_rank.mul_(mix))
        return correction.add_(x), gate


class Dory2LoopSeam(nn.Module):
    """Condition the input of every loop after the first, and gate the output of each loop."""

    def __init__(self, config: Dory2Config, num_rows: int, prefix: str = "") -> None:
        super().__init__()
        hidden, cond = config.hidden_size, config.loop_conditioning_hidden_size
        self.entry_norm = RMSNorm(hidden, config.rms_norm_eps)
        for name in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
            head = ReplicatedLinear(cond, hidden, bias=True, prefix=add_prefix(name, prefix))
            setattr(self, name, head)
        # Entry scale, entry shift and input mix. The exit gate is used at the end of a loop.
        self.register_buffer("_entry", torch.empty(num_rows, 3 * hidden), persistent=False)
        self.register_buffer("_exit", torch.empty(num_rows, hidden), persistent=False)

    def fill_tables(self, conds: torch.Tensor, is_first_loop: torch.Tensor) -> None:
        scale, shift, mix = self._entry.chunk(3, dim=-1)
        scale.copy_(1 + self.entry_gamma.forward(conds)[0])
        shift.copy_(self.entry_beta.forward(conds)[0])
        mix.copy_(self.input_mix.forward(conds)[0])
        # The gate of the first loop starts open, and those of the later loops start closed.
        prior = is_first_loop.to(conds.dtype).unsqueeze(-1)
        self._exit.copy_(prior + self.exit_gate.forward(conds)[0])

    def enter(
        self, loop_input: torch.Tensor, injection: torch.Tensor, row: torch.Tensor | int
    ) -> torch.Tensor:
        scale, shift, mix = self._entry[row].chunk(3, dim=-1)
        x = torch.addcmul(shift, scale, self.entry_norm.forward(loop_input))
        return x.addcmul_(mix, injection)

    def leave(
        self, state: torch.Tensor, new_state: torch.Tensor, row: torch.Tensor | int
    ) -> torch.Tensor:
        return torch.addcmul(state, self._exit[row], new_state - state)


class Dory2StateUpdate(nn.Module):
    """Move the recurrent state toward the core's output, by a gate on the loop input."""

    def __init__(self, hidden_size: int, prefix: str = "") -> None:
        super().__init__()
        self.proj = ReplicatedLinear(
            hidden_size, hidden_size, bias=True, prefix=add_prefix("proj", prefix)
        )
        self.base_alpha_raw = nn.Parameter(torch.empty(hidden_size), requires_grad=False)

    def forward(
        self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        logits, _ = self.proj.forward(loop_input)
        beta = logits.sigmoid_().mul_(F.softplus(self.base_alpha_raw))
        return torch.addcmul(state, beta, new_state - state)


class Dory2Attention(nn.Module):
    """Grouped-query attention without a position encoding."""

    def __init__(self, config: ModelConfig, layer_id: int, prefix: str = "") -> None:
        super().__init__()
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_qo_heads,
            config.num_kv_heads,
            bias=False,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self._qo_dim = self.qkv_proj.num_heads * config.head_dim
        self._kv_dim = self.qkv_proj.num_kv_heads * config.head_dim
        self.o_proj = RowParallelLinear(
            config.num_qo_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("o_proj", prefix),
        )
        self.attn = AttentionLayer(
            layer_id=layer_id,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
        )

    @nvtx_annotate("MHA")
    def forward(
        self, x: torch.Tensor, *, cache_layer_id: int, loops: Dory2LoopState | None = None
    ) -> torch.Tensor:
        """loops is set if the loops overwrite each other's KV; then the K/V of a token past its
        loop count is written again."""
        qkv, _ = self.qkv_proj.forward(x)
        q, kv = qkv.split([self._qo_dim, 2 * self._kv_dim], dim=-1)
        if loops is not None and loops.active is not None:
            if cache_layer_id in loops.last_kv:
                kv = torch.where(loops.active.unsqueeze(-1), kv, loops.last_kv[cache_layer_id])
            loops.last_kv[cache_layer_id] = kv
        k, v = kv.split(self._kv_dim, dim=-1)
        output, _ = self.o_proj.forward(self.attn.forward(q, k, v, cache_layer_id=cache_layer_id))
        return output


class Dory2MLP(nn.Module):
    """Squared-ReLU MLP."""

    def __init__(self, hidden_size: int, intermediate_size: int, prefix: str = "") -> None:
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            hidden_size, intermediate_size, bias=False, prefix=add_prefix("up_proj", prefix)
        )
        self.down_proj = RowParallelLinear(
            intermediate_size, hidden_size, bias=False, prefix=add_prefix("down_proj", prefix)
        )

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.up_proj.forward(x)
        output, _ = self.down_proj.forward(x.relu_().square_())
        return output


class Dory2DecoderLayer(nn.Module):
    """One pre-norm residual layer: a gated delta product, attention, or an MLP."""

    def __init__(
        self,
        config: ModelConfig,
        hf_config: Dory2Config,
        layer_id: int,
        num_rows: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._layer_id = layer_id
        self.kind = hf_config.layer_types[layer_id]
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        mixer_prefix = add_prefix("mixer", prefix)
        self.mixer: nn.Module
        if self.kind == "linear_attention":
            self.mixer = GatedDeltaProduct(
                config.hidden_size,
                num_value_heads=hf_config.linear_num_value_heads,
                value_head_dim=hf_config.linear_value_head_dim,
                num_key_heads=hf_config.linear_num_key_heads,
                key_head_dim=hf_config.linear_key_head_dim,
                num_householder=hf_config.linear_num_householder,
                rms_norm_eps=config.rms_norm_eps,
                prefix=mixer_prefix,
            )
        elif self.kind == "full_attention":
            self.mixer = Dory2Attention(config, layer_id, mixer_prefix)
        else:
            self.mixer = Dory2MLP(config.hidden_size, config.intermediate_size, mixer_prefix)
        self.loop_conditioning = (
            Dory2LoopConditioning(hf_config, num_rows, add_prefix("loop_conditioning", prefix))
            if layer_id >= hf_config.n_input_layers
            else None
        )

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        x: torch.Tensor,
        state_id: int,
        row: torch.Tensor | int | None,
        loops: Dory2LoopState | None = None,
    ) -> torch.Tensor:
        """Run on the KV cache or the recurrent state state_id, with one row of the tables for all
        tokens or for each."""
        y = self.norm.forward(x)
        if self.loop_conditioning is not None:
            assert row is not None
            y, gate = self.loop_conditioning.modulate(y, row)
        if self.kind == "linear_attention":
            span = None if loops is None else loops.layer_span
            y = self.mixer.forward(y, state_layer_id=state_id, layer_span=span)
        elif self.kind == "full_attention":
            y = self.mixer.forward(y, cache_layer_id=state_id, loops=loops)
        else:
            y = self.mixer.forward(y)
        if self.loop_conditioning is not None:
            y.mul_(gate)
        return y.add_(x)


class Dory2Model(BaseLoopedModel):
    def __init__(self, config: ModelConfig, prefix: str = "") -> None:
        hf_config = config.hf_config
        if not isinstance(hf_config, Dory2Config):
            raise TypeError(f"Dory2Model requires a Dory2Config, got {type(hf_config).__name__}")
        if config.prefill_loop_steps != config.loop_steps:
            raise ValueError("Dory 2.0 requires the same loop steps for prefill and decode")
        if config.loop_params.exit_threshold is not None:
            raise ValueError("Dory 2.0 has no early exit: it is conditioned on the loop count")

        types = hf_config.layer_types
        core_start = hf_config.n_input_layers
        coda_start = core_start + hf_config.n_recurrent_layers
        stages = {
            "prelude": types[:core_start],
            "core": types[core_start:coda_start],
            "coda": types[coda_start:],
        }
        super().__init__(
            loop_steps=config.loop_steps,
            prefill_loop_steps=config.prefill_loop_steps,
            # Only attention layers own KV cache slots.
            num_prelude_layers=stages["prelude"].count("full_attention"),
            num_core_layers=stages["core"].count("full_attention"),
            num_coda_layers=stages["coda"].count("full_attention"),
        )
        self.hf_config = hf_config
        self.num_householder = hf_config.linear_num_householder
        self._core_start, self._coda_start = core_start, coda_start
        self._num_gdp = {stage: kinds.count("linear_attention") for stage, kinds in stages.items()}
        # The index of each layer among the layers of its kind and stage.
        self._local_ids = [
            kinds[:i].count(kind) for kinds in stages.values() for i, kind in enumerate(kinds)
        ]
        num_rows = loop_table_row(self.loop_steps, self.loop_steps) + 1
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=add_prefix("embed_tokens", prefix)
        )
        self.layers = nn.ModuleList(
            [
                Dory2DecoderLayer(config, hf_config, i, num_rows, add_prefix(f"layers.{i}", prefix))
                for i in range(len(types))
            ]
        )
        self.loop_conditioner = Dory2LoopConditioner(
            hf_config.loop_conditioning_hidden_size, add_prefix("loop_conditioner", prefix)
        )
        self.loop_seam = Dory2LoopSeam(hf_config, num_rows, add_prefix("loop_seam", prefix))
        self.state_update = Dory2StateUpdate(config.hidden_size, add_prefix("state_update", prefix))
        self.norm_f = RMSNorm(config.hidden_size, config.rms_norm_eps)

    @property
    def loop_cache_policy(self) -> Literal["depth_indexed", "shared", "last_exited"]:
        return self._loop_cache_policy

    @loop_cache_policy.setter
    def loop_cache_policy(self, policy: Literal["depth_indexed", "shared", "last_exited"]) -> None:
        if policy == "last_exited":
            raise ValueError("Dory 2.0 supports depth-indexed and shared KV, not last-exited KV")
        # The mode is a setting of the checkpoint in vLLM, and the published one leaves it out.
        kv_mode = getattr(self.hf_config, "recurrent_kv_cache_mode", None)
        modes = {None: policy, "per_loop": "depth_indexed", "last_loop": "shared"}
        if kv_mode not in modes:
            raise ValueError(f"Unknown recurrent_kv_cache_mode {kv_mode!r}")
        if policy != (expected := modes[kv_mode]):
            raise ValueError(
                f"The checkpoint sets recurrent_kv_cache_mode={kv_mode!r}, which does not match "
                f"the KV cache policy {policy!r}. Set --loop-cache-policy to {expected!r}."
            )
        self._loop_cache_policy = policy

    @property
    def num_gdp_visits(self) -> int:
        """The number of recurrent states per request: every loop has its own."""
        return (
            self._num_gdp["prelude"]
            + self.loop_steps * self._num_gdp["core"]
            + self._num_gdp["coda"]
        )

    def gdp_state_shapes(self) -> dict[GDPStateType, tuple[int, ...]]:
        return next(m for m in self.modules() if isinstance(m, GatedDeltaProduct)).state_shapes()

    def fill_loop_tables(self) -> None:
        """Compute the conditioning vectors of every loop count from the loaded weights."""
        max_loops = self.hf_config.loop_conditioning_max_loops
        conds, is_first_loop = [], []
        for num_loops in range(1, self.loop_steps + 1):
            budget = min(num_loops, max_loops) / max_loops
            for step in range(num_loops + 1):
                assert len(conds) == loop_table_row(num_loops, step)
                progress = (step + 1) / num_loops if step < num_loops else 1.0
                conds.append(self.loop_conditioner.forward(progress, budget))
                is_first_loop.append(step == 0)
        cond_rows = torch.stack(conds)
        self.loop_seam.fill_tables(cond_rows, torch.tensor(is_first_loop, device=cond_rows.device))
        for layer in self.layers:
            if layer.loop_conditioning is not None:
                layer.loop_conditioning.fill_tables(cond_rows)

    def cdb_state_spec(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Describe shapes and dtypes of per-token states retained between CDB execution stages."""
        weight = self.embed_tokens.weight
        hidden = ((weight.shape[-1],), weight.dtype)
        return {"hidden": hidden, "injection": hidden}

    def _run_layers(
        self,
        x: torch.Tensor,
        start: int,
        end: int,
        kv_start: int,
        gdp_start: int,
        row: torch.Tensor | int | None,
        loops: Dory2LoopState | None = None,
    ) -> torch.Tensor:
        for i in range(start, end):
            layer = self.layers[i]
            first = gdp_start if layer.kind == "linear_attention" else kv_start
            x = layer.forward(x, first + self._local_ids[i], row, loops)
        return x

    def forward_prelude(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.embed_tokens.forward(input_ids)
        x = self._run_layers(x, 0, self._core_start, self.prelude_cache_layer_index(0), 0, None)
        # The prelude output is both the initial recurrent state and the injection.
        return x, x

    def core_step(
        self,
        hidden_states: torch.Tensor,
        loop_step: int | torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run one loop, whose step is the same for all tokens or a tensor with one per token."""
        assert injection is not None
        loops = self._batch_loop_state()
        if isinstance(loop_step, torch.Tensor):
            ctx = get_global_ctx()
            loops.layer_span = ctx.sconv_state_pool.layer_span(
                ctx.batch.gdp_metadata.state_indices,
                loop_step * self._num_gdp["core"],
                max_offset=(self.loop_steps - 1) * self._num_gdp["core"],
            )
        return self._core_step(hidden_states, loop_step, injection, loops)

    def _batch_loop_state(self) -> Dory2LoopState:
        """The loop state of a batch with one token per request."""
        counts = get_global_ctx().batch.loop_counts
        return Dory2LoopState(self.loop_steps if counts is None else counts.long())

    def _core_step(
        self,
        hidden_states: torch.Tensor,
        loop_step: int | torch.Tensor,
        injection: torch.Tensor,
        loops: Dory2LoopState,
    ) -> torch.Tensor:
        row = loops.core_row(loop_step)
        loop_input = hidden_states + injection
        x = loop_input
        if isinstance(loop_step, torch.Tensor):
            entered = self.loop_seam.enter(loop_input, injection, row)
            x = torch.where((loop_step > 0).unsqueeze(-1), entered, loop_input)
            first_state_loop = 0
        else:
            if loop_step > 0:
                x = self.loop_seam.enter(loop_input, injection, row)
            first_state_loop = loop_step
        x = self._run_layers(
            x,
            self._core_start,
            self._coda_start,
            self.core_cache_layer_index(0, loop_step),
            self._num_gdp["prelude"] + first_state_loop * self._num_gdp["core"],
            row,
            loops if self.loop_cache_policy == "shared" else None,
        )
        new_state = self.state_update.forward(hidden_states, x, loop_input)
        new_state = self.loop_seam.leave(hidden_states, new_state, row)
        if loops.active is None:
            return new_state
        return torch.where(loops.active.unsqueeze(-1), new_state, hidden_states)

    def forward_coda(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._forward_coda(hidden_states, self._batch_loop_state())

    def _forward_coda(self, hidden_states: torch.Tensor, loops: Dory2LoopState) -> torch.Tensor:
        x = self._run_layers(
            hidden_states,
            self._coda_start,
            len(self.layers),
            self.coda_cache_layer_index(0),
            self.num_gdp_visits - self._num_gdp["coda"],
            loops.coda_row(),
        )
        return self.norm_f.forward(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run every token for its own loop count: the batch runs its largest one, and a token
        that has reached its count keeps its hidden state."""
        batch = get_global_ctx().batch
        num_loops = batch.num_loops
        if num_loops is None:
            num_loops, counts = self.loop_steps, self.loop_steps
        elif batch.is_prefill and min(batch.loop_counts_cpu) == num_loops:
            counts = num_loops
        else:
            # Decode graphs serve every mix of loop counts, so decoding always takes this path.
            counts = batch.loop_counts.long()
            if batch.is_prefill:
                counts = torch.repeat_interleave(
                    counts, batch.extend_lens, output_size=len(input_ids)
                )
        loops = Dory2LoopState(counts)
        hidden_states, injection = self.forward_prelude(input_ids)
        for loop_step in range(num_loops):
            hidden_states = self._core_step(hidden_states, loop_step, injection, loops)
        return self._forward_coda(hidden_states, loops)


class Dory2ForCausalLM(BaseLoopedForCausalLM):
    model: Dory2Model

    @property
    def max_request_loops(self) -> int:
        return self.model.loop_steps

    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if quant_config is not None:
            raise ValueError("Dory 2.0 does not support quantized checkpoints")
        self.config = config
        self.quant_config = quant_config
        self.model = Dory2Model(config, prefix=add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=add_prefix("lm_head", prefix)
        )
        self.logits_processor = LogitsProcessor(config)

    def _packed_parameter(self, name: str) -> tuple[str, int | str | None]:
        """Map a checkpoint name to its parameter and the shard of a fused projection."""
        if ".mixer." not in name:
            return name, None
        layer, _, parameter = name.partition(".mixer.")
        role = parameter.removesuffix(".weight")
        kind = self.model.layers[int(layer.rpartition(".")[2])].kind
        if kind == "linear_attention" and role in GatedDeltaProduct.projection_roles:
            return f"{layer}.mixer.in_proj.weight", GatedDeltaProduct.projection_roles.index(role)
        if kind == "full_attention" and role in ("q_proj", "k_proj", "v_proj"):
            return f"{layer}.mixer.qkv_proj.weight", role[0]
        return name, None

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        """Load every checkpoint tensor exactly once."""
        params = dict(self.named_parameters())
        expected = {}
        for name in params:
            stem = name.removesuffix(".weight")
            if stem.endswith(".in_proj"):
                expected[name] = set(range(len(GatedDeltaProduct.projection_roles)))
            elif stem.endswith(".qkv_proj"):
                expected[name] = {"q", "k", "v"}
            else:
                expected[name] = {None}
        for checkpoint_name, weight in weights:
            name, shard = self._packed_parameter(checkpoint_name)
            if shard not in expected.get(name, ()):
                raise ValueError(f"Unexpected or repeated checkpoint tensor: {checkpoint_name}")
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, weight)
            else:
                loader(param, weight, shard)
            expected[name].remove(shard)
        if missing := sorted(name for name, shards in expected.items() if shards):
            raise ValueError(f"Missing checkpoint tensors for: {missing}")
        self.post_load_weights()
        return set(params)

    def post_load_weights(self) -> None:
        self.model.fill_loop_tables()


__all__ = ["Dory2ForCausalLM"]
