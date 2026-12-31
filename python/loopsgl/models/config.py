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
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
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
    def is_moe(self) -> bool:
        return "moe" in self.model_type

    @classmethod
    def from_hf(
        cls, config: PretrainedConfig, *, loop_params: LoopParams | None = None
    ) -> ModelConfig:
        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        model_type = getattr(config, "model_type", "")
        num_experts = getattr(config, "num_local_experts", getattr(config, "num_experts", 0))
        num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        moe_intermediate_size = getattr(config, "moe_intermediate_size", 0)
        norm_topk_prob = getattr(config, "norm_topk_prob", False)
        architectures = getattr(config, "architectures", None) or []

        # Transformers 5 moves rope_theta into rope_parameters, as read in SGLang's qwen3.py.
        rope_parameters = getattr(config, "rope_parameters", None)
        if rope_parameters and "rope_theta" in rope_parameters:
            rope_theta = rope_parameters["rope_theta"]
            rope_scaling = rope_parameters
        else:
            rope_theta = getattr(config, "rope_theta", None)
            rope_scaling = getattr(config, "rope_scaling", None)
        if rope_theta is None:
            raise ValueError("The model config must define rope_theta")
        params = loop_params or LoopParams()
        decode_steps = (
            params.loop_steps if params.loop_steps is not None else getattr(config, "loop_steps", 1)
        )

        return cls(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=config.max_position_embeddings,
                base=rope_theta,
                scaling=rope_scaling,
                is_neox_style=getattr(
                    config, "rope_is_neox_style", getattr(config, "rope_is_neox", True)
                ),
            ),
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            norm_topk_prob=norm_topk_prob,
            sliding_window_size=getattr(config, "sliding_window_size", -1),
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
