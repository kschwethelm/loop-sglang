from __future__ import annotations

import re
from math import isfinite
from typing import TYPE_CHECKING, Optional

import torch
from loopsgl.configs import HuginnConfig
from loopsgl.core import get_global_ctx
from loopsgl.layers import AttentionLayer, RMSNorm, RMSNormFused, get_rope
from loopsgl.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.layers.vocab_parallel_embedding import VocabParallelEmbedding
from loopsgl.runtime_context import get_parallel
from loopsgl.utils import add_prefix, init_logger, nvtx_annotate
from torch import nn

from ..qwen2 import Qwen2MLP
from ..utils import build_lm_head
from .base import BaseLoopedForCausalLM, BaseLoopedModel
from .exit_gates import relative_state_change

if TYPE_CHECKING:
    from ..config import ModelConfig, RotaryConfig


logger = init_logger(__name__)


class HuginnAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rotary_config: RotaryConfig,
        head_dim: Optional[int] = None,
        layer_id: int = 0,
        bias: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_parallel().tp_size
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim if head_dim is not None else hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # Huginn adds its query/key bias after rounding the projection to the model dtype.
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=bias,
            skip_bias_add=True,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        scaling = rotary_config.scaling
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=tuple(scaling.items()) if scaling else None,
            is_neox_style=rotary_config.is_neox_style,
        )
        self.attn = AttentionLayer(
            layer_id=layer_id,
            num_qo_heads=self.total_num_heads,
            num_kv_heads=self.total_num_kv_heads,
            head_dim=self.head_dim,
        )

    @nvtx_annotate("MHA")
    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cache_layer_id: int | None = None,
        core_metadata_depth: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, bias = self.qkv_proj.forward(hidden_states)
        del hidden_states
        if bias is not None:
            qkv.add_(bias)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb.forward(get_global_ctx().batch.positions, q, k)
        attn_output = self.attn.forward(
            q, k, v, cache_layer_id=cache_layer_id, core_metadata_depth=core_metadata_depth
        )
        output, _ = self.o_proj.forward(attn_output)
        return output


class HuginnDecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        hf_config: HuginnConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = HuginnAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            rotary_config=config.rotary_config,
            head_dim=config.head_dim,
            layer_id=layer_id,
            bias=hf_config.attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.mlp = Qwen2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_2 = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)

        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        x: torch.Tensor,
        *,
        cache_layer_id: int | None = None,
        core_metadata_depth: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm.forward(x)
        x = self.self_attn.forward(
            x, cache_layer_id=cache_layer_id, core_metadata_depth=core_metadata_depth
        )
        x = self.input_layernorm_2.forward(x, residual)[0]
        residual = x
        x = self.post_attention_layernorm.forward(x)
        x = self.mlp.forward(x)
        x = self.post_attention_layernorm_2.forward(x, residual)[0]
        return x


class HuginnModel(BaseLoopedModel):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        hf_config = config.hf_config
        if not isinstance(hf_config, HuginnConfig):
            raise TypeError(f"HuginnModel requires a HuginnConfig, got {type(hf_config).__name__}")
        super().__init__(
            loop_steps=config.loop_steps,
            prefill_loop_steps=config.prefill_loop_steps,
            num_core_layers=hf_config.num_core_layers,
            num_prelude_layers=hf_config.num_prelude_layers,
            num_coda_layers=hf_config.num_coda_layers,
            exit_threshold=config.loop_params.exit_threshold,
        )
        threshold = self.loop_params.exit_threshold
        if threshold is not None and (not isfinite(threshold) or threshold < 0):
            raise ValueError("Huginn exit_threshold must be finite and nonnegative")
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )

        def build(stage: str, count: int, layer_offset: int) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    HuginnDecoderLayer(
                        config,
                        hf_config,
                        layer_offset + index,
                        quant_config=quant_config,
                        prefix=add_prefix(f"{stage}.{index}", prefix),
                    )
                    for index in range(count)
                ]
            )

        self.prelude = build("prelude", hf_config.num_prelude_layers, 0)
        self.adapter = ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=hf_config.bias,
            quant_config=quant_config,
            prefix=add_prefix("adapter", prefix),
        )
        self.layers = build("layers", hf_config.num_core_layers, hf_config.num_prelude_layers)
        coda_layer_offset = hf_config.num_prelude_layers + hf_config.num_core_layers
        self.coda = build("coda", hf_config.num_coda_layers, coda_layer_offset)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._embed_scale = hf_config.init_values["embed_scale"]
        self._state_init_std = hf_config.init_values["std"]
        self._state_init = hf_config.state_init
        if self._state_init != "zero" and self._state_init_std > 0:
            logger.warning_rank0(
                "Huginn uses random loop-state initialization. "
                "This makes the forward pass non-deterministic. "
                "Prefix caching, chunked prefill, and retraction with recomputation can change outputs."
            )

    def cdb_state_spec(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Describe shapes and dtypes of per-token states retained between CDB execution stages."""
        weight = self.embed_tokens.weight
        hidden = ((weight.shape[-1],), weight.dtype)
        return {"hidden": hidden, "injection": hidden, "exit": hidden}

    def forward_prelude(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        injection = self.embed_tokens.forward(input_ids)
        injection = injection * self._embed_scale
        for layer_id, layer in enumerate(self.prelude):
            injection = layer.forward(
                injection, cache_layer_id=self.prelude_cache_layer_index(layer_id)
            )
        if self._state_init != "zero" and self._state_init_std > 0:
            state = torch.empty_like(injection)
            std = self._state_init_std
            torch.nn.init.trunc_normal_(state, std=std, a=-3 * std, b=3 * std)
            state.mul_(self._embed_scale)
        else:
            state = torch.zeros_like(injection)
        return state, injection

    def core_step(
        self,
        hidden_states: torch.Tensor,
        loop_step: int | torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        assert injection is not None
        x, _ = self.adapter.forward(torch.cat([hidden_states, injection], dim=-1))
        for layer_id, layer in enumerate(self.layers):
            x = layer.forward(
                x,
                cache_layer_id=self.core_cache_layer_index(layer_id, loop_step),
                core_metadata_depth=(
                    loop_step if layer_id == 0 and self.loop_cache_policy == "last_exited" else None
                ),
            )
        return x

    def init_exit_state(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Use the initial recurrent state as the first comparison's previous state."""
        return hidden_states

    def exit_signal(
        self,
        hidden_states: torch.Tensor,
        exit_state: torch.Tensor,
        loop_step: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Threshold relative state change to request an exit."""
        return (
            relative_state_change(hidden_states, exit_state) < self.loop_params.exit_threshold,
            hidden_states,
        )

    def forward_coda(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.norm.forward(hidden_states)
        for layer_id, layer in enumerate(self.coda):
            x = layer.forward(x, cache_layer_id=self.coda_cache_layer_index(layer_id))
        x = self.norm.forward(x)
        return x


_BOUNDARY_LAYER = re.compile(r"^model\.(prelude|coda)\.(\d+)\.")


class HuginnForCausalLM(BaseLoopedForCausalLM):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = HuginnModel(config, quant_config, prefix=add_prefix("model", prefix))
        self.lm_head = build_lm_head(config, self.model.embed_tokens, quant_config, prefix)

    def map_weight_name(self, name: str) -> str | None:
        """Skip the prelude and coda layers that a layout override removes.

        Huginn can run with fewer prelude and coda layers than its checkpoint has; only the
        leading layers of each stage are built.
        """
        match = _BOUNDARY_LAYER.match(name)
        if match is not None and int(match.group(2)) >= len(getattr(self.model, match.group(1))):
            return None
        return name


__all__ = ["HuginnForCausalLM"]
