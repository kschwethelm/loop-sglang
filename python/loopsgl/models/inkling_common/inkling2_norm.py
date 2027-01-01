# Adapted from SGLang v1.0.1: python/sglang/srt/models/inkling_common/inkling2_norm.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the pre-norm scale, which no looped checkpoint has, and ROCm.

from __future__ import annotations

import torch
from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm
from torch import nn


class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        output_dtype: torch.dtype | None = None,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.output_dtype = output_dtype
        self.weight = (
            nn.Parameter(torch.ones(hidden_size), requires_grad=False)
            if elementwise_affine
            else None
        )

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps, output_dtype=self.output_dtype, out=out)
