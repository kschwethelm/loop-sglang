# Adapted from SGLang v0.5.20: python/sglang/srt/models/qwen3.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Adapted from qwen2.py
# Config: modules take Loop-SGLang's ModelConfig, where SGLang passes the Hugging Face config.
# Global context: forwards read positions and the batch from get_global_ctx(), and the LM head
# projects the selected rows itself, where SGLang calls LogitsProcessor.
# Kernels: forward bodies keep Loop-SGLang's kernels and the fused residual RMSNorm, and
# AttentionLayer replaces RadixAttention.
# Removed features: pipeline parallelism, data-parallel attention, LayerCommunicator, the NPU and
# aiter paths, mRoPE, EAGLE3 and DFlash capture, the pooler, split prefill, KV-cache scales and
# deterministic RL kernels.

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Set, Tuple

import torch
from torch import nn

from loopsgl.core import get_global_ctx
from loopsgl.layers import AttentionLayer, RMSNorm, RMSNormFused, get_rope
from loopsgl.layers.linear import QKVParallelLinear, RowParallelLinear
from loopsgl.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.model_loader.weight_utils import default_weight_loader
from loopsgl.runtime_context import get_parallel
from loopsgl.utils import add_prefix, init_logger, nvtx_annotate

from .base import BaseLLMModel
from .qwen2 import Qwen2MLP as Qwen3MLP
from .qwen2 import Qwen2Model
from .utils import apply_qk_norm, build_lm_head

if TYPE_CHECKING:
    from .config import ModelConfig

logger = init_logger(__name__)


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        rope_theta: float = 1000000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        head_dim: Optional[int] = None,
        max_position_embeddings: int = 32768,
        quant_config: Optional[QuantizationConfig] = None,
        rms_norm_eps: float = None,
        attention_bias: bool = False,
        prefix: str = "",
        # Config: ModelConfig's rotary style, which SGLang's Qwen3 leaves at NeoX.
        is_neox_style: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.tp_size = get_parallel().tp_size
        self.total_num_heads = num_heads
        attn_tp_size = get_parallel().attn_tp_size

        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.tp_rank = get_parallel().tp_rank

        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        # Kernels: get_rope caches instances, so rope_scaling is passed as a hashable tuple.
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=tuple(rope_scaling.items()) if rope_scaling else None,
            is_neox_style=is_neox_style,
        )
        # Kernels: AttentionLayer takes global head counts.
        self.attn = AttentionLayer(
            layer_id=layer_id,
            num_qo_heads=self.total_num_heads,
            num_kv_heads=self.total_num_kv_heads,
            head_dim=self.head_dim,
        )

    def forward_prepare_native(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv, _ = self.qkv_proj.forward(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = apply_qk_norm(
            q=q,
            k=k,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            head_dim=self.head_dim,
        )
        q, k = self.rotary_emb.forward(positions, q, k)
        return q, k, v

    @nvtx_annotate("MHA")
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q, k, v = self.forward_prepare_native(get_global_ctx().batch.positions, hidden_states)
        del hidden_states
        attn_output = self.attn.forward(q, k, v)
        output, _ = self.o_proj.forward(attn_output)
        return output


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        rotary_config = config.rotary_config
        self.self_attn = Qwen3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            layer_id=layer_id,
            rope_theta=rotary_config.base,
            rope_scaling=rotary_config.scaling,
            head_dim=config.head_dim,
            max_position_embeddings=rotary_config.max_position,
            quant_config=quant_config,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config.hf_config, "attention_bias", False),
            prefix=add_prefix("self_attn", prefix),
            is_neox_style=rotary_config.is_neox_style,
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        # Kernels: the fused residual RMSNorm replaces LayerCommunicator.
        self.input_layernorm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)

        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class Qwen3Model(Qwen2Model):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            decoder_layer_type=Qwen3DecoderLayer,
        )


class Qwen3ForCausalLM(BaseLLMModel):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = Qwen3Model(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = build_lm_head(config, self.model.embed_tokens, quant_config, prefix)
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def forward(self) -> LogitsProcessorOutput:
        batch = get_global_ctx().batch
        hidden_states = self.model.forward(batch.input_ids)
        return self.logits_processor(batch.input_ids, hidden_states, self.lm_head, batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            if not name.startswith("model.") and (
                name.startswith("layers.")
                or name.startswith("embed_tokens.")
                or name.startswith("norm.")
            ):
                name = add_prefix(name, "model")

            if "rotary_emb.inv_freq" in name or "projector" in name:
                continue
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if name in params_dict.keys():
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                elif not (name == "lm_head.weight" and self.config.tie_word_embeddings):
                    # Removed features: a tied checkpoint's lm_head.weight is skipped silently.
                    logger.warning(f"Parameter {name} not found in params_dict")
        return loaded_params


__all__ = ["Qwen3ForCausalLM"]
