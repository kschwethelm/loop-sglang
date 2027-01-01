# Adapted from vLLM pull request 69214: vllm/model_executor/layers/mamba/gated_delta_product.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Licensed under the Apache License, Version 2.0. See LICENSES/vllm.txt.
# Global context: the state pool and the metadata of the step come from the global context.
# Removed features: speculative decoding, batches that mix prefill and decode rows, and the other
# prefill backends.

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from loopsgl.core import get_global_ctx
from loopsgl.distributed import divide, get_tp_info
from loopsgl.kernel.triton.causal_conv1d_prefill import causal_conv1d_prefill
from loopsgl.kernel.triton.gated_delta_product import (
    fused_recurrent_gated_delta_product,
    gated_group_rms_norm,
)
from loopsgl.kernel.triton.gdp_chunk_prefill import gdp_chunk_prefill
from loopsgl.kvcache.sconv_pool import GDPStateType, LayerSpan
from loopsgl.model_loader.weight_utils import default_weight_loader
from loopsgl.utils import add_prefix, nvtx_annotate

from .linear import MergedColumnParallelLinear, RowParallelLinear

CONV_KERNEL_SIZE = 4


def _load_tp_shard(sections: list[int]) -> Callable[[nn.Parameter, torch.Tensor], None]:
    """Return a loader that takes this rank's part of every section of the first dimension."""

    def load(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        tp_info = get_tp_info()
        shards = [
            section.chunk(tp_info.size)[tp_info.rank] for section in loaded_weight.split(sections)
        ]
        default_weight_loader(param, torch.cat(shards))

    return load


class GatedGroupRMSNorm(nn.Module):
    """RMSNorm of x * silu(z) over groups of channels."""

    def __init__(self, hidden_size: int, eps: float, group_size: int) -> None:
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        local_size = divide(hidden_size, get_tp_info().size)
        self.weight = nn.Parameter(torch.ones(local_size), requires_grad=False)
        self.weight.weight_loader = _load_tp_shard([hidden_size])

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        gated_group_rms_norm(x, z, self.weight, out, self.eps, self.group_size)
        return out


class GatedDeltaProduct(nn.Module):
    """Linear attention with num_householder delta-rule updates per token.

    One projection yields the output gate z, the value and key of every update, the query, the
    write strengths b and the decay input a. Values, keys and query pass a causal convolution.
    A tensor-parallel rank holds whole key heads and the value heads that belong to them.
    A looped layer passes the state layer of each visit to forward.
    """

    # The sections of in_proj in the order of its output, by the checkpoint's projection names.
    projection_roles = ("z_proj", "v_proj", "k_proj", "q_proj", "b_proj", "a_proj")

    def __init__(
        self,
        hidden_size: int,
        *,
        num_value_heads: int,
        value_head_dim: int,
        num_key_heads: int,
        key_head_dim: int,
        num_householder: int,
        rms_norm_eps: float,
        prefix: str = "",
    ) -> None:
        super().__init__()
        try:
            from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
        except ImportError as exc:
            raise ImportError(
                "Dory 2.0 gated delta product layers require the `sglang` extra."
            ) from exc
        self._causal_conv1d_update = causal_conv1d_update
        tp_size = get_tp_info().size
        if num_key_heads % tp_size or num_value_heads % tp_size:
            raise ValueError(
                f"The {num_key_heads} key heads and {num_value_heads} value heads of a gated delta "
                f"product must be divisible by the tensor parallel size {tp_size}"
            )
        m = num_householder
        # The heads of this rank.
        self.num_value_heads = num_value_heads // tp_size
        self.value_head_dim = value_head_dim
        self.num_key_heads = num_key_heads // tp_size
        self.key_head_dim = key_head_dim
        self.num_householder = m
        value_dim, key_dim = num_value_heads * value_head_dim, num_key_heads * key_head_dim
        conv_sections = [value_dim] * m + [key_dim] * (m + 1)
        self.conv_dim = sum(conv_sections) // tp_size
        # Every update has its own sections, so that a rank gets its heads of each.
        self.in_proj = MergedColumnParallelLinear(
            hidden_size,
            [value_dim, *conv_sections] + [num_value_heads] * (m + 1),
            bias=False,
            prefix=add_prefix("in_proj", prefix),
        )
        self.in_proj.weight.weight_loader = self._load_projection
        self._sections = [
            value_dim // tp_size,
            self.conv_dim,
            m * self.num_value_heads,
            self.num_value_heads,
        ]
        self.conv1d = nn.ParameterDict(
            {
                "weight": nn.Parameter(
                    torch.empty(self.conv_dim, 1, CONV_KERNEL_SIZE), requires_grad=False
                )
            }
        )
        self.conv1d["weight"].weight_loader = _load_tp_shard(conv_sections)
        self.dt_bias = nn.Parameter(torch.empty(self.num_value_heads), requires_grad=False)
        self.A_log = nn.Parameter(
            torch.empty(self.num_value_heads, dtype=torch.float32), requires_grad=False
        )
        for param in (self.dt_bias, self.A_log):
            param.weight_loader = _load_tp_shard([num_value_heads])
        self.norm = GatedGroupRMSNorm(value_dim, rms_norm_eps, value_dim // num_key_heads)
        self.out_proj = RowParallelLinear(
            value_dim, hidden_size, bias=False, prefix=add_prefix("out_proj", prefix)
        )

    def _load_projection(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, role_index: int
    ) -> None:
        """Load one of projection_roles, which holds the sections of all its updates."""
        m = self.num_householder
        sections_per_role = [1, m, m, 1, m, 1]
        first = sum(sections_per_role[:role_index])
        for i, section in enumerate(loaded_weight.chunk(sections_per_role[role_index])):
            self.in_proj.weight_loader(param, section, first + i)

    def state_shapes(self) -> dict[GDPStateType, tuple[int, ...]]:
        return {
            GDPStateType.SSM: (self.num_value_heads, self.value_head_dim, self.key_head_dim),
            GDPStateType.CONV: (self.conv_dim, CONV_KERNEL_SIZE - 1),
        }

    @nvtx_annotate("GDP")
    def forward(
        self,
        x: torch.Tensor,
        *,
        state_layer_id: int,
        layer_span: LayerSpan | None = None,
    ) -> torch.Tensor:
        """layer_span is set if the rows of a decode batch are at different state layers, counted
        from state_layer_id."""
        ctx = get_global_ctx()
        metadata = ctx.batch.gdp_metadata
        if layer_span is None:
            layer_span = LayerSpan(1, metadata.state_indices)
        num_layers, state_indices = layer_span
        conv_state = ctx.sconv_state_pool.state(GDPStateType.CONV, state_layer_id, num_layers)
        ssm_state = ctx.sconv_state_pool.state(GDPStateType.SSM, state_layer_id, num_layers)
        projected, _ = self.in_proj.forward(x)
        z, qkv, b, a = projected.split(self._sections, dim=-1)
        conv_weight = self.conv1d["weight"].squeeze(1)
        # The decode kernel leaves the rows of padding requests untouched.
        out = torch.zeros(
            x.shape[0],
            self.num_value_heads,
            self.value_head_dim,
            dtype=x.dtype,
            device=x.device,
        )
        if ctx.batch.is_decode:
            conv_out = self._causal_conv1d_update(
                qkv,
                conv_state,
                conv_weight,
                None,
                "silu",
                conv_state_indices=state_indices,
                pad_slot_id=0,
            )
            fused_recurrent_gated_delta_product(
                conv_out,
                b,
                a,
                self.A_log,
                self.dt_bias,
                ssm_state,
                out,
                num_householder=self.num_householder,
                num_groups=self.num_key_heads,
                num_heads=self.num_value_heads,
                state_dim=self.key_head_dim,
                head_dim=self.value_head_dim,
                ssm_state_indices=state_indices,
            )
        else:
            assert metadata.query_start_loc is not None and metadata.chunks is not None
            assert metadata.has_initial_state is not None
            conv_out = causal_conv1d_prefill(
                qkv,
                conv_weight,
                conv_state,
                metadata.query_start_loc,
                metadata.state_indices,
                metadata.has_initial_state,
                metadata.checkpoint_offsets,
                metadata.checkpoint_indices,
            )
            gdp_chunk_prefill(
                conv_out,
                b,
                a,
                self.A_log,
                self.dt_bias,
                ssm_state,
                metadata.state_indices,
                metadata.has_initial_state,
                metadata.chunks,
                num_groups=self.num_key_heads,
                checkpoint_offsets=metadata.checkpoint_offsets,
                checkpoint_indices=metadata.checkpoint_indices,
                out=out,
            )
        del qkv, conv_out, b, a
        normed = self.norm.forward(out.flatten(1), z)
        del out, z, projected
        output, _ = self.out_proj.forward(normed)
        return output
