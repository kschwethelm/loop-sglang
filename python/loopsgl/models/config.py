from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Union

import torch
from transformers import PretrainedConfig

from loopsgl.core import LoopParams
from loopsgl.utils import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class RotaryConfig:
    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, Any] | None
    is_neox_style: bool = True


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    # The number of valid token ids, without the padding rows some checkpoints store.
    vocab_size: int
    context_len: int
    intermediate_size: int
    rms_norm_eps: float
    # None for models without rotary position embedding.
    rotary_config: RotaryConfig | None
    hidden_act: str
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    model_type: str
    architectures: list[str]
    # The number of preceding tokens a windowed layer attends to, and -1 without a window.
    # Follows SGLang's attention-layer attribute, which is the HF window size minus one.
    sliding_window_size: int = -1
    # Whether short convolutions keep a state per request, besides the KV cache.
    has_sconv_state: bool = False
    # Whether gated delta product layers keep a recurrent state per request.
    has_gdp_state: bool = False
    # Whether a learned relative position bias replaces RoPE.
    has_relative_attention: bool = False
    loop_params: LoopParams = LoopParams(loop_steps=1)
    hf_config: PretrainedConfig | None = None

    @property
    def loop_steps(self) -> int:
        return 1 if self.loop_params.loop_steps is None else self.loop_params.loop_steps

    @property
    def prefill_loop_steps(self) -> int:
        steps = self.loop_params.prefill_loop_steps
        return self.loop_steps if steps is None else steps

    @property
    def supports_request_loops(self) -> bool:
        """Whether full-depth batching can run each request at its own loop count."""
        return self.model_type == "dory2"

    @property
    def is_moe(self) -> bool:
        return "moe" in self.model_type

    @classmethod
    def from_hf(
        cls, config: PretrainedConfig, *, loop_params: LoopParams | None = None
    ) -> ModelConfig:
        # Multimodal checkpoints nest the language model's fields in text_config.
        text_config = config.get_text_config()
        num_kv_heads = getattr(text_config, "num_key_value_heads", text_config.num_attention_heads)
        head_dim = (
            getattr(text_config, "head_dim", None)
            or text_config.hidden_size // text_config.num_attention_heads
        )
        tie_word_embeddings = getattr(text_config, "tie_word_embeddings", False)
        model_type = getattr(config, "model_type", "")
        num_experts = getattr(
            text_config, "num_local_experts", getattr(text_config, "num_experts", 0)
        )
        num_experts_per_tok = getattr(text_config, "num_experts_per_tok", 0)
        moe_intermediate_size = getattr(text_config, "moe_intermediate_size", 0)
        norm_topk_prob = getattr(text_config, "norm_topk_prob", False)
        architectures = getattr(config, "architectures", None) or []
        vocab_size = getattr(text_config, "unpadded_vocab_size", None) or text_config.vocab_size
        context_len = text_config.max_position_embeddings

        sliding_window_size = getattr(text_config, "sliding_window_size", -1)
        loop_steps = getattr(text_config, "loop_steps", 1)
        has_sconv_state = text_config.model_type == "inkling2_loop_text"
        has_gdp_state = text_config.model_type == "dory2"
        has_relative_attention = getattr(text_config, "d_rel", None) is not None
        if text_config.model_type == "inkling2_loop_text":
            # Inkling's window counts the current token.
            sliding_window_size -= 1
            loop_steps = text_config.loop_num_passes
            # The page table holds the whole context of every request slot, so the full 1M tokens
            # are opt-in through --max-seq-len-override.
            context_len = min(context_len, 131072)

        # Transformers 5 moves rope_theta into rope_parameters, as read in SGLang's qwen3.py.
        rope_parameters = getattr(text_config, "rope_parameters", None)
        if rope_parameters and "rope_theta" in rope_parameters:
            rope_theta = rope_parameters["rope_theta"]
            rope_scaling = rope_parameters
        else:
            rope_theta = getattr(text_config, "rope_theta", None)
            rope_scaling = getattr(text_config, "rope_scaling", None)
        if rope_theta is not None:
            rotary_config = RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=context_len,
                base=rope_theta,
                scaling=rope_scaling,
                is_neox_style=getattr(
                    text_config, "rope_is_neox_style", getattr(text_config, "rope_is_neox", True)
                ),
            )
        elif has_relative_attention or has_gdp_state:
            # Attention next to gated delta product layers has no position encoding at all.
            rotary_config = None
        else:
            raise ValueError("The model config must define rope_theta")
        params = loop_params or LoopParams()
        decode_steps = params.loop_steps if params.loop_steps is not None else loop_steps

        return cls(
            num_layers=text_config.num_hidden_layers,
            num_qo_heads=text_config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=text_config.hidden_size,
            vocab_size=vocab_size,
            context_len=context_len,
            intermediate_size=text_config.intermediate_size,
            hidden_act=text_config.hidden_act,
            rms_norm_eps=text_config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            rotary_config=rotary_config,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            norm_topk_prob=norm_topk_prob,
            sliding_window_size=sliding_window_size,
            has_sconv_state=has_sconv_state,
            has_gdp_state=has_gdp_state,
            has_relative_attention=has_relative_attention,
            model_type=model_type,
            architectures=architectures,
            loop_params=LoopParams(
                loop_steps=decode_steps,
                exit_threshold=params.exit_threshold,
                prefill_loop_steps=(
                    params.prefill_loop_steps
                    if params.prefill_loop_steps is not None
                    else decode_steps
                ),
            ),
            hf_config=config,
        )


# Adapted from SGLang v0.5.20: python/sglang/srt/configs/model_config.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
_STR_DTYPE_TO_TORCH_DTYPE = {
    "half": torch.float16,
    "float16": torch.float16,
    "float": torch.float32,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def get_and_verify_dtype(
    config: Union[PretrainedConfig, Dict[str, Any]],
    dtype: Union[str, torch.dtype],
) -> torch.dtype:
    """Resolve inference dtype from checkpoint metadata and explicit overrides."""
    # Checkpoint dtype metadata can be absent or None.
    if isinstance(config, dict):
        config_dtype = config.get("dtype", None) or config.get("torch_dtype", None)
    else:
        config_dtype = getattr(config, "dtype", None)
    if isinstance(config_dtype, str):
        config_dtype = _STR_DTYPE_TO_TORCH_DTYPE.get(config_dtype, None)
    if config_dtype is None:
        config_dtype = torch.float32

    if isinstance(dtype, str):
        dtype = dtype.lower()
        if dtype == "auto":
            if config_dtype == torch.float32:
                # Following the common practice, we use float16 for float32 models.
                torch_dtype = torch.float16
            else:
                torch_dtype = config_dtype
        else:
            if dtype not in _STR_DTYPE_TO_TORCH_DTYPE:
                raise ValueError(f"Unknown dtype: {dtype}")
            torch_dtype = _STR_DTYPE_TO_TORCH_DTYPE[dtype]
    elif isinstance(dtype, torch.dtype):
        torch_dtype = dtype
    else:
        raise ValueError(f"Unknown dtype: {dtype}")

    if torch_dtype != config_dtype:
        if torch_dtype == torch.float32:
            logger.debug("Upcasting %s to %s.", config_dtype, torch_dtype)
        elif config_dtype == torch.float32:
            logger.debug("Downcasting %s to %s.", config_dtype, torch_dtype)
        else:
            logger.debug("Casting %s to %s.", config_dtype, torch_dtype)

    return torch_dtype
