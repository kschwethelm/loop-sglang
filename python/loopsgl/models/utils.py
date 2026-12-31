# Adapted from SGLang v0.5.20: python/sglang/srt/models/utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Kernels: apply_qk_norm normalizes in place with Loop-SGLang's RMSNorm.forward_inplace.
# Removed features: the fused QK-norm kernels, the CPU kernel and the alternate stream.

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from loopsgl.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from loopsgl.utils import add_prefix

if TYPE_CHECKING:
    from loopsgl.layers import RMSNorm
    from loopsgl.layers.quantization import QuantizationConfig
    from loopsgl.models import ModelConfig


def apply_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply QK normalization for query and key tensors.

    Args:
        q: Query tensor of shape [batch_size, ...]
        k: Key tensor of shape [batch_size, ...]
        q_norm: RMSNorm layer for query normalization
        k_norm: RMSNorm layer for key normalization
        head_dim: Dimension of each attention head

    Returns:
        Tuple of normalized query and key tensors
    """
    batch_size = q.size(0)
    q_norm.forward_inplace(q.view(batch_size, -1, head_dim))
    k_norm.forward_inplace(k.view(batch_size, -1, head_dim))
    return q, k


def build_lm_head(
    config: ModelConfig,
    embed_tokens: VocabParallelEmbedding,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
) -> ParallelLMHead:
    """Build the LM head, sharing the embedding's weight when the model ties them.

    Global context: SGLang's tied models use the embedding module itself as the head, which
    Loop-SGLang's head forward cannot run; a tied head is built on the meta device so it
    allocates no weight before ParallelLMHead.tie_weights.
    """
    if not config.tie_word_embeddings:
        return ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
    with torch.device("meta"):
        lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
    return lm_head.tie_weights(embed_tokens)


__all__ = ["apply_qk_norm", "build_lm_head"]
