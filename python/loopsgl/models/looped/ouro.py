from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Optional, Tuple

import torch
from loopsgl.configs import OuroConfig
from loopsgl.core import get_global_ctx
from loopsgl.kernel.exit_gates import ouro_exit_gate
from loopsgl.layers import AttentionLayer, RMSNorm, RMSNormFused, get_rope
from loopsgl.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from loopsgl.layers.logits_processor import LogitsProcessor
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.layers.vocab_parallel_embedding import VocabParallelEmbedding
from loopsgl.runtime_context import get_parallel
from loopsgl.utils import add_prefix, nvtx_annotate
from torch import nn

from ..qwen2 import Qwen2MLP
from ..utils import build_lm_head
from .base import BaseLoopedForCausalLM, BaseLoopedModel
from .exit_gates import cumulative_exit_probability

if TYPE_CHECKING:
    from ..config import ModelConfig, RotaryConfig


class OuroAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rotary_config: RotaryConfig,
        head_dim: Optional[int] = None,
        layer_id: int = 0,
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

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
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
        qkv, _ = self.qkv_proj.forward(hidden_states)
        del hidden_states
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb.forward(get_global_ctx().batch.positions, q, k)
        attn_output = self.attn.forward(
            q, k, v, cache_layer_id=cache_layer_id, core_metadata_depth=core_metadata_depth
        )
        output, _ = self.o_proj.forward(attn_output)
        return output


class OuroDecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = OuroAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            rotary_config=config.rotary_config,
            head_dim=config.head_dim,
            layer_id=layer_id,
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
        self.input_layernorm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        cache_layer_id: int | None = None,
        core_metadata_depth: int | torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(
            x, cache_layer_id=cache_layer_id, core_metadata_depth=core_metadata_depth
        )
        x = self.input_layernorm_2.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        x = self.post_attention_layernorm_2.forward(x)
        return x, residual


class OuroModel(BaseLoopedModel):
    prelude_is_stateless = True

    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        hf_config = config.hf_config
        if not isinstance(hf_config, OuroConfig):
            raise TypeError(f"OuroModel requires an OuroConfig, got {type(hf_config).__name__}")
        super().__init__(
            loop_steps=config.loop_steps,
            prefill_loop_steps=config.prefill_loop_steps,
            num_core_layers=config.num_layers,
            exit_threshold=config.loop_params.exit_threshold,
        )
        threshold = self.loop_params.exit_threshold
        if threshold is not None and not 0 < threshold <= 1:
            raise ValueError("Ouro exit_threshold must be in (0, 1]")
        self._exit_gate_type = hf_config.exit_gate_type
        preloop = self._exit_gate_type == "preloop"
        minimum = 2 if preloop else 1
        self.min_loop_steps = (
            minimum if hf_config.min_loop_steps is None else hf_config.min_loop_steps
        )
        if not minimum <= self.min_loop_steps <= self.loop_steps:
            raise ValueError(f"Ouro min_loop_steps must be an integer in [{minimum}, loop_steps]")
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = nn.ModuleList(
            [
                OuroDecoderLayer(
                    config,
                    layer_id,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                )
                for layer_id in range(config.num_layers)
            ]
        )
        self.norm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)
        self.early_exit_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=True,
            quant_config=None,
            prefix=add_prefix("early_exit_gate", prefix),
        )
        if preloop:
            preloop_gate_width = hf_config.total_ut_steps
            if self.loop_steps > preloop_gate_width:
                raise ValueError(
                    f"Ouro preloop supports at most {preloop_gate_width} recurrent steps"
                )
            self.preloop_exit_gate = ReplicatedLinear(
                config.hidden_size,
                preloop_gate_width,
                bias=True,
                quant_config=None,
                prefix=add_prefix("preloop_exit_gate", prefix),
            )

    def cdb_state_spec(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Describe shapes and dtypes of per-token states retained between CDB execution stages."""
        weight = self.embed_tokens.weight
        hidden = ((weight.shape[-1],), weight.dtype)
        return {"hidden": hidden, "exit": ((), torch.float32)}

    def phase_uses_attention(self, phase: Literal["prelude", "core", "coda"]) -> bool:
        return phase == "core"

    def get_fused_prelude_embedding(self) -> torch.Tensor | None:
        if self._exit_gate_type == "preloop":
            return None
        if self.embed_tokens.tp_size != 1:
            return None
        # Padded rows must not win the fused argmax.
        return self.embed_tokens.weight[: self.embed_tokens.num_embeddings]

    def forward_prelude(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.embed_tokens.forward(input_ids), None

    def core_step(
        self,
        hidden_states: torch.Tensor,
        loop_step: int | torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        x = hidden_states
        residual: torch.Tensor | None = None
        for layer_id, layer in enumerate(self.layers):
            x, residual = layer.forward(
                x,
                residual,
                cache_layer_id=self.core_cache_layer_index(layer_id, loop_step),
                core_metadata_depth=(
                    loop_step if layer_id == 0 and self.loop_cache_policy == "last_exited" else None
                ),
            )
        return self.norm.forward(x, residual)[0]

    def init_exit_state(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Initialize the exit depth or cumulative probability for each token."""
        if self._exit_gate_type == "preloop":
            threshold = self.loop_params.exit_threshold
            assert threshold is not None
            logits = self.preloop_exit_gate.forward(hidden_states)[0].float()
            cdf = logits.softmax(dim=-1).cumsum(dim=-1)
            depths = (cdf < threshold).sum(dim=-1) + 1
            return depths.clamp(self.min_loop_steps, self.loop_steps).float()
        return torch.zeros(hidden_states.shape[0], dtype=torch.float32, device=hidden_states.device)

    def exit_signal(
        self,
        hidden_states: torch.Tensor,
        exit_state: torch.Tensor,
        loop_step: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Signal exit at the selected depth or cumulative probability threshold."""
        if self._exit_gate_type == "preloop":
            # CDB consumes the signal one step later in its default mode.
            return loop_step + 2 >= exit_state, exit_state
        logits = self.early_exit_gate.forward(hidden_states)[0].squeeze(-1)
        if logits.is_cuda:
            # use efficient kernel if not on CPU
            return ouro_exit_gate(
                logits,
                exit_state,
                loop_step,
                threshold=self.loop_params.exit_threshold,
                min_loop_steps=self.min_loop_steps,
                lookahead=self._exit_gate_type == "lookahead",
            )
        next_exit_state = cumulative_exit_probability(logits, exit_state)
        exit_depth = loop_step + 1 + (self._exit_gate_type == "lookahead")
        signal = (next_exit_state >= self.loop_params.exit_threshold) & (
            exit_depth >= self.min_loop_steps
        )
        return signal, next_exit_state

    def forward_coda(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class OuroForCausalLM(BaseLoopedForCausalLM):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = OuroModel(config, quant_config, prefix=add_prefix("model", prefix))
        self.lm_head = build_lm_head(config, self.model.embed_tokens, quant_config, prefix)
        self.logits_processor = LogitsProcessor(config)

    def map_weight_name(self, name: str) -> str | None:
        """Load the configured exit gate into early_exit_gate and skip the other gates.

        Each checkpoint carries early_exit_gate, lookahead_exit_gate and preloop_exit_gate.
        With the lookahead gate, the original early_exit_gate tensors are skipped, so file order
        cannot decide which tensor wins.
        """
        gate_type = self.model._exit_gate_type
        if name.startswith("model.early_exit_gate."):
            return None if gate_type == "lookahead" else name
        if name.startswith("model.lookahead_exit_gate."):
            if gate_type != "lookahead":
                return None
            return name.replace("lookahead_exit_gate", "early_exit_gate", 1)
        if name.startswith("model.preloop_exit_gate."):
            return name if gate_type == "preloop" else None
        return name


__all__ = ["OuroForCausalLM"]
