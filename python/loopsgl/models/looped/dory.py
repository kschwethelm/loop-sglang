# Adapted from vLLM v0.34.0: vllm/model_executor/models/dory.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Optional, cast

import torch
from loopsgl.configs import DoryConfig
from loopsgl.core import get_global_ctx
from loopsgl.distributed import get_tp_info
from loopsgl.kernel.ngpt import (
    l2_norm,
    qk_l2_norm_,
    residual_update,
    scaled_silu_mul_l2_norm,
    sigmoid_gate_l2_norm,
)
from loopsgl.layers import AttentionLayer, get_rope
from loopsgl.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from loopsgl.layers.logits_processor import LogitsProcessor, _get_softcap_kernels
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from loopsgl.utils import add_prefix, nvtx_annotate, set_weight_attrs
from torch import nn

from .base import BaseLoopedForCausalLM, BaseLoopedModel
from .exit_gates import relative_state_change

if TYPE_CHECKING:
    from ..config import ModelConfig


# Dory follows the nGPT design: hidden states, projections, and weights are unit-normalized.
# The fused nGPT kernels compute normalization and the learned scales in FP32 and round to the model
# dtype at the same points as the reference implementation in vLLM
# (vllm/model_executor/models/dory.py).
# The learned scales are parameters in the model dtype. The FP32 values the kernels read are
# non-persistent buffers that fill_derived_buffers computes from them after loading.


class DoryAttention(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        hf_config: DoryConfig,
        layer_id: int,
        layer_type: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        head_dim = config.head_dim
        self._qo_dim = config.num_qo_heads * head_dim
        self._kv_dim = config.num_kv_heads * head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            head_dim,
            config.num_qo_heads,
            config.num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.g_proj = ReplicatedLinear(
            config.hidden_size,
            self._qo_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("g_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self._qo_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        self.sqk = nn.Parameter(torch.empty(self._qo_dim), requires_grad=False)
        self.s_gate = nn.Parameter(torch.empty(self._qo_dim), requires_grad=False)
        self.register_buffer(
            "_q_scale", torch.empty(self._qo_dim, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_gate_scale", torch.empty(self._qo_dim, dtype=torch.float32), persistent=False
        )

        # Each attention layer type has its own RoPE base.
        rope = hf_config.rope_parameters[layer_type]
        rotary_config = config.rotary_config
        self.rotary_emb = get_rope(
            head_dim=head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rope["rope_theta"],
            rope_scaling=None,
            is_neox_style=rotary_config.is_neox_style,
        )
        self.attn = AttentionLayer(
            layer_id=layer_id,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            head_dim=head_dim,
            sliding_window_size=(
                config.sliding_window_size if layer_type == "sliding_attention" else -1
            ),
        )

        self._head_dim = head_dim
        self._eps = config.rms_norm_eps
        gate_init = hf_config.attention_output_gate_logit_scale_init
        if gate_init is None:
            gate_init = math.sqrt(config.hidden_size)
        self._sqk_factor = math.sqrt(head_dim) / hf_config.initializer_range
        self._s_gate_factor = math.sqrt(gate_init) / hf_config.initializer_range

    def fill_derived_buffers(self) -> None:
        self._q_scale.copy_((self.sqk.float() * self._sqk_factor).square())
        self._gate_scale.copy_((self.s_gate.float() * self._s_gate_factor).square())

    @nvtx_annotate("MHA")
    def forward(
        self,
        x: torch.Tensor,
        *,
        cache_layer_id: int | None = None,
        core_metadata_depth: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj.forward(x)
        gate, _ = self.g_proj.forward(x)
        del x
        q, k, v = qkv.split([self._qo_dim, self._kv_dim, self._kv_dim], dim=-1)
        q, k = self.rotary_emb.forward(get_global_ctx().batch.positions, q, k)
        # Normalization follows RoPE because the per-channel query scales do not commute with it.
        qk_l2_norm_(q, k, self._q_scale, self._head_dim, self._eps)
        o = self.attn.forward(
            q, k, v, cache_layer_id=cache_layer_id, core_metadata_depth=core_metadata_depth
        )
        o = sigmoid_gate_l2_norm(o, gate, self._gate_scale, self._eps)
        del gate
        output, _ = self.o_proj.forward(o)
        return output


class DoryMLP(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported activation function: {config.hidden_act}")
        size = config.intermediate_size
        self.suv_gate = nn.Parameter(torch.empty(size), requires_grad=False)
        self.suv_up = nn.Parameter(torch.empty(size), requires_grad=False)
        self.register_buffer(
            "_gate_scale", torch.empty(size, dtype=torch.float32), persistent=False
        )
        self.register_buffer("_up_scale", torch.empty(size, dtype=torch.float32), persistent=False)
        self._eps = config.rms_norm_eps
        self._suv_factor = math.sqrt(config.hidden_size)

    def fill_derived_buffers(self) -> None:
        self._gate_scale.copy_(self.suv_gate.float() * self._suv_factor)
        self._up_scale.copy_(self.suv_up.float() * self._suv_factor)

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj.forward(x)
        del x
        y = scaled_silu_mul_l2_norm(gate_up, self._gate_scale, self._up_scale, self._eps)
        del gate_up
        output, _ = self.down_proj.forward(y)
        return output


class DoryAttentionLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        hf_config: DoryConfig,
        layer_id: int,
        layer_type: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = DoryAttention(
            config,
            hf_config,
            layer_id,
            layer_type,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        size = config.hidden_size
        self.attn_alpha = nn.Parameter(torch.empty(size), requires_grad=False)
        self.register_buffer("_rate", torch.empty(size, dtype=torch.float32), persistent=False)
        self._alpha_factor = hf_config.ngpt_alpha_init / hf_config.initializer_range
        self._eps = config.rms_norm_eps
        self._layer_id = layer_id

    def fill_derived_buffers(self) -> None:
        self._rate.copy_((self.attn_alpha.float() * self._alpha_factor).abs())

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        x: torch.Tensor,
        *,
        cache_layer_id: int | None = None,
        core_metadata_depth: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        o = self.self_attn.forward(
            x, cache_layer_id=cache_layer_id, core_metadata_depth=core_metadata_depth
        )
        return residual_update(x, o, self._rate, self._eps)


class DoryMLPLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        hf_config: DoryConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.mlp = DoryMLP(config, quant_config=quant_config, prefix=add_prefix("mlp", prefix))
        size = config.hidden_size
        self.mlp_alpha = nn.Parameter(torch.empty(size), requires_grad=False)
        self.register_buffer("_rate", torch.empty(size, dtype=torch.float32), persistent=False)
        self._alpha_factor = hf_config.ngpt_alpha_init / hf_config.initializer_range
        self._eps = config.rms_norm_eps
        self._layer_id = layer_id

    def fill_derived_buffers(self) -> None:
        self._rate.copy_((self.mlp_alpha.float() * self._alpha_factor).abs())

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return residual_update(x, self.mlp.forward(x), self._rate, self._eps)


class DoryLMHead(ParallelLMHead):
    """LM head with a learned per-token logit scale, applied in FP32."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        initializer_range: float,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(num_embeddings, embedding_dim, quant_config=quant_config, prefix=prefix)
        size = self.num_embeddings_per_partition
        # Loaded like a head bias, so it is sharded and padded with the vocabulary.
        self.logit_scale = nn.Parameter(torch.empty(size), requires_grad=False)
        set_weight_attrs(self.logit_scale, {"output_dim": 0, "weight_loader": self.weight_loader})
        self.register_buffer("_scale", torch.empty(size, dtype=torch.float32), persistent=False)
        self._initializer_range = initializer_range

    def fill_derived_buffers(self) -> None:
        self._scale.copy_(self.logit_scale.float() / self._initializer_range)


class DoryLogitsProcessor(LogitsProcessor):
    """Scale the FP32 logits of each token, where SGLang's logit_scale is one number."""

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: ParallelLMHead,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert isinstance(lm_head, DoryLMHead)
        logits = super()._compute_lm_head(hidden_states, lm_head)
        if out is not None and out.shape == logits.shape:
            if logits.is_cuda and logits.dtype in (torch.float16, torch.bfloat16):
                cast_to_float32_logits, _ = _get_softcap_kernels()
                if cast_to_float32_logits is not None:
                    logits = cast_to_float32_logits(logits, out)
                else:
                    logits = out.copy_(logits)
            else:
                logits = out.copy_(logits)
        return logits.float().mul_(lm_head._scale)


class DoryModel(BaseLoopedModel):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        hf_config = config.hf_config
        if not isinstance(hf_config, DoryConfig):
            raise TypeError(f"DoryModel requires a DoryConfig, got {type(hf_config).__name__}")
        if get_tp_info().size != 1:
            raise ValueError("Dory supports tensor parallel size 1 only")

        types = hf_config.layer_types
        core_start = hf_config.n_input_layers
        coda_start = core_start + hf_config.n_recurrent_layers
        stages = {
            "prelude": range(core_start),
            "layers": range(core_start, coda_start),
            "coda": range(coda_start, len(types)),
        }
        # Only attention layers own KV cache slots.
        attention_windows = {
            phase: [
                config.sliding_window_size if types[i] == "sliding_attention" else -1
                for i in stages[stage]
                if types[i] != "mlp"
            ]
            for phase, stage in (("prelude", "prelude"), ("core", "layers"), ("coda", "coda"))
        }
        num_attention = {
            name: sum(types[i] != "mlp" for i in indices) for name, indices in stages.items()
        }
        super().__init__(
            loop_steps=config.loop_steps,
            prefill_loop_steps=config.prefill_loop_steps,
            num_core_layers=num_attention["layers"],
            num_prelude_layers=num_attention["prelude"],
            num_coda_layers=num_attention["coda"],
            exit_threshold=config.loop_params.exit_threshold,
        )
        self._attention_windows = attention_windows
        threshold = self.loop_params.exit_threshold
        if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
            raise ValueError("Dory exit_threshold must be finite and nonnegative")

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )

        def build(stage: str) -> nn.ModuleList:
            layers: list[nn.Module] = []
            for local, i in enumerate(stages[stage]):
                layer_prefix = add_prefix(f"{stage}.{local}", prefix)
                if types[i] == "mlp":
                    layers.append(DoryMLPLayer(config, hf_config, i, quant_config, layer_prefix))
                else:
                    layers.append(
                        DoryAttentionLayer(
                            config, hf_config, i, types[i], quant_config, layer_prefix
                        )
                    )
            return nn.ModuleList(layers)

        self.prelude = build("prelude")
        self.layers = build("layers")
        self.coda = build("coda")
        # The module path of each physical layer, for remapping checkpoint names.
        self._layer_paths = [
            (stage, local, "mlp" if types[i] == "mlp" else "self_attn")
            for stage, indices in stages.items()
            for local, i in enumerate(indices)
        ]
        self._eps = config.rms_norm_eps
        self.initializer_range = hf_config.initializer_range

    def runtime_parameter_name(self, name: str) -> str:
        """Map a checkpoint name to its module path; module paths are returned unchanged."""
        if name == "backbone.embeddings.weight":
            return "model.embed_tokens.weight"
        if not name.startswith("backbone.layers."):
            return name
        index, _, parameter = name.removeprefix("backbone.layers.").partition(".")
        stage, local, sublayer = self._layer_paths[int(index)]
        return f"model.{stage}.{local}.{parameter.replace('mixer.', f'{sublayer}.', 1)}"

    def _run_layers(
        self,
        x: torch.Tensor,
        layers: nn.ModuleList,
        cache_layer_index: Callable[[int], int],
        core_metadata_depth: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention_id = 0
        for layer in layers:
            if isinstance(layer, DoryAttentionLayer):
                x = layer.forward(
                    x,
                    cache_layer_id=cache_layer_index(attention_id),
                    core_metadata_depth=core_metadata_depth if attention_id == 0 else None,
                )
                attention_id += 1
            else:
                x = cast(DoryMLPLayer, layer).forward(x)
        return x

    def attention_sliding_window_sizes(self) -> dict[str, list[int]]:
        return {phase: list(windows) for phase, windows in self._attention_windows.items()}

    def cdb_state_spec(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Describe shapes and dtypes of per-token states retained between CDB execution stages."""
        weight = self.embed_tokens.weight
        hidden = ((weight.shape[-1],), weight.dtype)
        return {"hidden": hidden, "injection": hidden, "exit": hidden}

    def forward_prelude(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.embed_tokens.forward(input_ids)
        x = self._run_layers(x, self.prelude, self.prelude_cache_layer_index)
        # The prelude output is both the initial recurrent state and the injection.
        return x, x

    def core_step(
        self,
        hidden_states: torch.Tensor,
        loop_step: int | torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        assert injection is not None
        x = l2_norm(hidden_states + injection, self._eps)
        x = self._run_layers(
            x,
            self.layers,
            lambda layer_id: self.core_cache_layer_index(layer_id, loop_step),
            core_metadata_depth=loop_step if self.loop_cache_policy == "last_exited" else None,
        )
        return l2_norm(x, self._eps)

    def init_exit_state(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Use the initial recurrent state as the first comparison's previous state."""
        return hidden_states

    def exit_signal(
        self,
        hidden_states: torch.Tensor,
        exit_state: torch.Tensor,
        loop_step: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Threshold relative state change to request an exit.

        Dory has no trained exit gate, so this is Huginn's convergence criterion.
        """
        return (
            relative_state_change(hidden_states, exit_state) < self.loop_params.exit_threshold,
            hidden_states,
        )

    def forward_coda(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._run_layers(hidden_states, self.coda, self.coda_cache_layer_index)


class DoryForCausalLM(BaseLoopedForCausalLM):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = model = DoryModel(config, quant_config, prefix=add_prefix("model", prefix))
        self.lm_head = DoryLMHead(
            config.vocab_size,
            config.hidden_size,
            initializer_range=model.initializer_range,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = DoryLogitsProcessor(config)

    def map_weight_name(self, name: str) -> str | None:
        return cast(DoryModel, self.model).runtime_parameter_name(name)

    def post_load_weights(self) -> None:
        """Compute the FP32 values the kernels read from the loaded learned scales."""
        for module in self.modules():
            if isinstance(module, _DERIVED_BUFFER_MODULES):
                module.fill_derived_buffers()


_DERIVED_BUFFER_MODULES = (DoryAttention, DoryMLP, DoryAttentionLayer, DoryMLPLayer, DoryLMHead)


__all__ = ["DoryForCausalLM"]
