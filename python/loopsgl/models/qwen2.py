# Adapted from SGLang v0.5.20: python/sglang/srt/models/qwen2.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Adapted from llama2.py
# Modify details for the adaptation of Qwen2 model.
# Config: modules take Loop-SGLang's ModelConfig, where SGLang passes the Hugging Face config.
# Global context: forwards read positions and the batch from get_global_ctx().
# Kernels: forward bodies keep Loop-SGLang's kernels and the fused residual RMSNorm.
# Removed features: Qwen2Attention, Qwen2DecoderLayer and Qwen2ForCausalLM (Qwen3 provides its
# own), pipeline parallelism, data-parallel attention, EAGLE3 capture, KV-cache scales,
# deterministic RL kernels and Qwen2MLP.load_weights.
# Removed features: Qwen2MLP also accepts gelu.

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from loopsgl.layers import RMSNormFused, gelu_and_mul, silu_and_mul
from loopsgl.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.layers.vocab_parallel_embedding import VocabParallelEmbedding
from loopsgl.utils import add_prefix, nvtx_annotate

if TYPE_CHECKING:
    from .config import ModelConfig

_ACT_FNS = {"silu": silu_and_mul, "gelu": gelu_and_mul}


class Qwen2MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        if hidden_act not in _ACT_FNS:
            raise ValueError(f"Unsupported activation: {hidden_act}.")
        self.act_fn = _ACT_FNS[hidden_act]

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj.forward(x)
        del x
        y = self.act_fn(gate_up)
        del gate_up
        output, _ = self.down_proj.forward(y)
        return output


class Qwen2Model(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )

        # Removed features: Qwen2DecoderLayer, so the caller passes its decoder layer type.
        assert decoder_layer_type is not None
        # Removed features: pipeline parallelism, so all layers live on every rank.
        self.layers = nn.ModuleList(
            [
                decoder_layer_type(
                    layer_id=idx,
                    config=config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{idx}", prefix),
                )
                for idx in range(config.num_layers)
            ]
        )
        self.start_layer, self.end_layer = 0, config.num_layers
        self.norm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]


__all__ = ["Qwen2MLP", "Qwen2Model"]
