# Adapted from SGLang v1.0.1: python/sglang/srt/models/inkling_common/inkling2_sconv.py and
# sconv.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: a looped layer runs once per pass and passes the state layer of each visit to
# forward, where SGLang overrides the module's layer_id for the duration of a visit.
# Decoding checkpoints are copied after the step instead of within the kernels.
# Removed features: target verification and ROCm.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sglang.kernels.ops.gemm.inkling2_linear import linear
from sglang.kernels.ops.mamba.inkling2_sconv import routed_sconv_epilogue, short_convolution
from sglang.kernels.ops.mamba.inkling_sconv import fused_gather_scatter_to_sconv_cache
from sglang.kernels.ops.mamba.inkling_sconv_triton import update_sconv_cache
from torch import nn

from loopsgl.core import get_global_ctx
from loopsgl.kvcache.sconv_pool import SconvType

from .sharding import shard_on_load

if TYPE_CHECKING:
    from loopsgl.core import ForwardBatch

    from .inkling2_moe import RoutedOutput


class ShortConvolution(nn.Module):
    """Causal depthwise convolution with a residual, over a few tokens of cached inputs.

    A dynamic convolution adds per-token kernels, projected from the layer input and shared by
    the channels of a head, to its static one. A sharded convolution has the channels of this rank.
    """

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        sconv_type: SconvType,
        *,
        is_dynamic: bool = False,
        dynamic_input_size: int | None = None,
        n_heads: int = 1,
        sharded: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.sconv_type = sconv_type
        self.is_dynamic = is_dynamic
        self.n_heads = n_heads
        if is_dynamic:
            assert dynamic_input_size is not None and hidden_size % n_heads == 0
            self.weight_proj = nn.Parameter(
                torch.empty(n_heads * kernel_size, dynamic_input_size), requires_grad=False
            )
            self.static_w = nn.Parameter(torch.empty(kernel_size, hidden_size), requires_grad=False)
        else:
            self.weight = nn.Parameter(
                torch.empty(hidden_size, 1, kernel_size), requires_grad=False
            )
        if sharded:
            for name, param in self.named_parameters():
                shard_on_load(param, dim=1 if name == "static_w" else 0)

    def _sconv_cache(self, cache_layer_id: int) -> torch.Tensor:
        """This module's own conv-state stream for one layer visit."""
        return get_global_ctx().sconv_state_pool.state(self.sconv_type, cache_layer_id)

    def kernel_weight(self) -> torch.Tensor:
        """The static kernel in the layout that the convolution kernels take."""
        return self.static_w if self.is_dynamic else self.weight.squeeze(1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        cache_layer_id: int,
        dynamic_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = forward_batch.sconv_metadata
        cache = self._sconv_cache(cache_layer_id)
        dynamic_weights = None
        if self.is_dynamic:
            assert dynamic_input is not None
            dynamic_weights = linear(dynamic_input.to(hidden_states.dtype), self.weight_proj).view(
                hidden_states.shape[0], self.n_heads, self.kernel_size
            )
        output = short_convolution(
            hidden_states,
            self.kernel_weight(),
            cache,
            meta.precomputed,
            dynamic_weights=dynamic_weights,
            decode=forward_batch.is_decode,
        )
        if forward_batch.is_prefill:
            if meta.track_conv_indices is not None:
                assert meta.track_cache_indices is not None and meta.track_mask is not None
                fused_gather_scatter_to_sconv_cache(
                    hidden_states,
                    cache,
                    meta.track_conv_indices,
                    meta.track_mask,
                    meta.track_cache_indices,
                )
            update_sconv_cache(
                x=hidden_states,
                sconv_cache=cache,
                cache_indices=meta.cache_indices,
                has_initial_state=meta.has_initial_state,
                query_start_loc=meta.query_start_loc,
            )
        return output

    def routed_decode_epilogue(
        self,
        routed: RoutedOutput,
        attention: torch.Tensor,
        partial: torch.Tensor | None,
        forward_batch: ForwardBatch,
        *,
        cache_layer_id: int,
    ) -> torch.Tensor:
        """Decode: combine routed expert rows, convolve, and return the residual
        update (partial + attention + conv, or attention + conv without partial)."""
        assert not self.is_dynamic
        return routed_sconv_epilogue(
            routed.rows,
            routed.src2dst,
            routed.top_k,
            self.kernel_weight(),
            self._sconv_cache(cache_layer_id),
            forward_batch.sconv_metadata.precomputed,
            attention,
            partial,
            round_bf16=routed.rows.dtype == torch.float32,
        )
