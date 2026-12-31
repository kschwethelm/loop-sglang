from typing import Any

from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig


# Adapted from vLLM v0.34.0: vllm/transformers_utils/configs/dory.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
@strict
class DoryConfig(PretrainedConfig):
    """Configuration of Dory, whose physical layers are each attention-only or MLP-only.

    The defaults describe Dory1.0-4B.
    Transformers runs the `validate_*` checks when the config is created and checks field types on assignment.
    """

    model_type = "dory"
    rms_norm_eps = 1e-6
    layer_type_names = ("sliding_attention", "full_attention", "mlp")

    vocab_size: int = 131072
    hidden_size: int = 2560
    intermediate_size: int = 7168
    num_hidden_layers: int = 72
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    max_position_embeddings: int = 262144
    hidden_act: str = "silu"
    initializer_range: float | int = 0.0177
    # The number of attended tokens in a sliding layer, including the current one.
    sliding_window: int | None = 1024
    rope_parameters: dict | None = None
    layer_types: list[str] | None = None
    ngpt_alpha_init: float | int = 0.05
    attention_output_gate_logit_scale_init: float | int | None = None
    attention_bias: bool = False
    mlp_bias: bool = False
    n_input_layers: int = 16
    n_recurrent_layers: int = 40
    n_output_layers: int = 16
    n_recurrent_loops: int = 2
    recurrent_kv_cache_mode: str = "per_loop"
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs: Any) -> None:
        if self.layer_types is None:
            self.layer_types = [
                "mlp" if i % 2 else "full_attention" if i % 8 == 6 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.rope_parameters is None:
            self.rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "default", "rope_theta": 10000000.0},
            }
        super().__post_init__(**kwargs)

    @property
    def loop_steps(self) -> int:
        return self.n_recurrent_loops

    @property
    def sliding_window_size(self) -> int:
        """Return the number of preceding tokens a sliding layer attends to, as in SGLang."""
        return self.sliding_window - 1 if self.sliding_window else -1

    @property
    def rope_theta(self) -> float:
        """Return a base for the model-wide RoPE config; each layer type sets its own."""
        rope = (self.rope_parameters or {}).values()
        return next((p["rope_theta"] for p in rope if p and p.get("rope_theta")), 10000.0)

    def validate_layer_type(self) -> None:
        """Accept MLP-only blocks, which the base check rejects."""
        if self.layer_types is None or any(
            kind not in self.layer_type_names for kind in self.layer_types
        ):
            raise ValueError(
                f"Dory layer_types needs one of {self.layer_type_names} per physical layer"
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("Dory layer_types needs one entry per physical layer")

    def validate_architecture(self) -> None:
        """Reject architecture settings that the Dory implementation would silently misread."""
        partitions = (self.n_input_layers, self.n_recurrent_layers, self.n_output_layers)
        if min(partitions) < 0 or sum(partitions) != self.num_hidden_layers:
            raise ValueError(
                "Dory input, recurrent, and output layers must sum to num_hidden_layers"
            )
        recurrent = self.layer_types[self.n_input_layers :][: self.n_recurrent_layers]
        if all(kind == "mlp" for kind in recurrent):
            raise ValueError("Dory requires attention in its recurrent layers")
        if "sliding_attention" in self.layer_types and (
            self.sliding_window is None or self.sliding_window < 1
        ):
            raise ValueError("Dory requires a positive sliding_window")
        if self.initializer_range <= 0:
            raise ValueError("Dory initializer_range must be positive")
        if self.recurrent_kv_cache_mode != "per_loop":
            raise ValueError("Dory only supports recurrent_kv_cache_mode='per_loop'")

    def validate_rope(self) -> None:
        """Require default, full-head RoPE for each attention layer type."""
        for kind in set(self.layer_types) - {"mlp"}:
            rope = (self.rope_parameters or {}).get(kind)
            if (
                rope is None
                or rope.get("rope_type", "default") != "default"
                or rope.get("partial_rotary_factor", 1.0) != 1.0
                or rope.get("rope_theta", 0) <= 0
            ):
                raise ValueError(f"Dory requires default, full-head RoPE for {kind}")
