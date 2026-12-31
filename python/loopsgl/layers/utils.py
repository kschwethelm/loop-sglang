# Adapted from SGLang v0.5.20: python/sglang/srt/layers/utils/common.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every helper except the one the linear weight loaders use.

import torch


def pad_or_narrow_weight(
    loaded_weight: torch.Tensor, input_dim: int, start_idx: int, shard_size: int
) -> torch.Tensor:
    # Padding with zeros for special case such as qwen2_5_VL's mlp which is not 8-aligned
    valid_size = max(loaded_weight.shape[input_dim] - start_idx, 0)

    if valid_size > 0:
        loaded_slice = loaded_weight.narrow(input_dim, start_idx, valid_size)
        pad_shape = list(loaded_weight.shape)
        pad_shape[input_dim] = shard_size - valid_size
        pad = torch.zeros(pad_shape, dtype=loaded_weight.dtype, device=loaded_weight.device)
        return torch.cat([loaded_slice, pad], dim=input_dim)

    # All padding
    pad_shape = list(loaded_weight.shape)
    pad_shape[input_dim] = shard_size
    return torch.zeros(pad_shape, dtype=loaded_weight.dtype, device=loaded_weight.device)
