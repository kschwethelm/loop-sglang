# Adapted from SGLang v0.5.20: python/sglang/srt/models/qwen2_moe.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Adapted from
# https://github.com/vllm-project/vllm/blob/c7f2cf2b7f67bce5842fedfdba508440fe257375/vllm/model_executor/models/qwen2_moe.py
# Config: modules take Loop-SGLang's ModelConfig, where SGLang passes the Hugging Face config.
# Kernels: forward bodies keep Loop-SGLang's kernels and the fused residual RMSNorm.
# Removed features: Qwen2MoeMLP, Qwen2MoeSparseMoeBlock, Qwen2MoeAttention,
# Qwen2MoeDecoderLayer and Qwen2MoeForCausalLM (Qwen3-MoE provides its own, and all its layers
# are sparse), pipeline parallelism, data-parallel attention, two-batch overlap and EAGLE3
# capture.

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from loopsgl.layers import RMSNormFused
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.layers.vocab_parallel_embedding import VocabParallelEmbedding
from loopsgl.utils import add_prefix

if TYPE_CHECKING:
    from .config import ModelConfig


class Qwen2MoeModel(nn.Module):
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

        # Removed features: Qwen2MoeDecoderLayer, so the caller passes its decoder layer type.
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

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]


__all__ = ["Qwen2MoeModel"]
