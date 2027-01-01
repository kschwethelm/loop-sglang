from typing import Any

from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig


# Adapted from vLLM pull request 69214: vllm/transformers_utils/configs/dory2.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSES/vllm.txt.
# Removed features: per-matrix quantization and the KV cache mode, which is --loop-cache-policy.
@strict
class Dory2Config(PretrainedConfig):
    """Configuration of Dory 2.0, whose layers are gated delta products, attention, or MLPs.

    The defaults describe Dory2.0-4B.
    Transformers runs the `validate_*` checks when the config is created.
    """

    model_type = "dory2"
    layer_type_names = ("linear_attention", "full_attention", "mlp")

    vocab_size: int = 131072
    hidden_size: int = 3072
    num_hidden_layers: int = 52
    layer_types: list[str] | None = None
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    # The default loop count of the checkpoint.
    n_recurrent_loops: int = 4
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    hidden_act: str = "relu2"
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 11
    pad_token_id: int | None = 11

    def __post_init__(self, **kwargs: Any) -> None:
        if self.layer_types is None:
            pattern = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
            kinds = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}
            self.layer_types = [kinds[kind] for kind in pattern]
        super().__post_init__(**kwargs)

    @property
    def loop_steps(self) -> int:
        return self.n_recurrent_loops

    def validate_layer_type(self) -> None:
        """Accept MLP-only layers, which the base check rejects."""
        if self.layer_types is None or len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("Dory 2.0 layer_types needs one entry per layer")
        if set(self.layer_types) - set(self.layer_type_names):
            raise ValueError(f"Dory 2.0 layer_types needs one of {self.layer_type_names} per layer")

    def validate_architecture(self) -> None:
        """Reject settings that the Dory 2.0 implementation would silently misread."""
        partitions = (self.n_input_layers, self.n_recurrent_layers, self.n_output_layers)
        if min(partitions) < 0 or sum(partitions) != self.num_hidden_layers:
            raise ValueError(
                "Dory 2.0 input, recurrent, and output layers must sum to num_hidden_layers"
            )
        if self.n_recurrent_layers < 1 or self.n_recurrent_loops < 1:
            raise ValueError("Dory 2.0 requires recurrent layers and a positive loop count")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        if self.linear_conv_kernel_dim != 4:
            raise ValueError("Dory 2.0 requires linear_conv_kernel_dim 4")
        if self.loop_conditioning_hidden_size % 2 or self.loop_conditioning_max_loops < 1:
            raise ValueError(
                "Dory 2.0 requires an even conditioning size and a positive loop budget"
            )
        if self.loop_adapter_rank < 1 or not self.loop_input_mixing:
            raise ValueError("Dory 2.0 requires the low-rank adapter and the loop input mixing")
        if self.hidden_act != "relu2" or self.rms_norm_eps <= 0:
            raise ValueError("Dory 2.0 requires relu2 and a positive rms_norm_eps")
        if getattr(self, "per_tensor_quantization", None) is not None:
            raise ValueError("Per-matrix quantized Dory 2.0 checkpoints are not supported")
