# Adapted from SGLang v1.0.1: python/sglang/srt/models/inkling_common/inkling2_attn.py and attn.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: a looped layer runs once per pass and passes the cache layer of each visit to
# forward, where SGLang holds one attention module per pass.
# Removed features: the multicast all-reduce, the padded-head decode path, which SM90 never takes for
# the supported checkpoints, unfused decode prologues, SM100, SM120 and ROCm kernels, target
# verification, and projection biases.

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import torch
from sglang.kernels.ops.attention.inkling2_attn import (
    combine_gate_sink,
    compute_log_scaling_tau,
    gate_sink,
)
from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue
from sglang.kernels.ops.gemm.inkling2_linear import (
    linear,
    linear_k_group_partials_pair,
    uses_k_groups,
)
from sglang.kernels.ops.layernorm.inkling2_qk_l2_clip import qk_l2_clip_fwd_cutedsl
from sglang.kernels.ops.memory.row_compact import row_compact_bf16
from torch import nn

from loopsgl.distributed import divide, get_tp_info
from loopsgl.kvcache.sconv_pool import SconvType
from loopsgl.layers import AttentionLayer
from loopsgl.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from loopsgl.utils import add_prefix

from .inkling2_norm import RMSNorm
from .inkling2_sconv import ShortConvolution
from .sharding import shard_on_load

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from loopsgl.core import ForwardBatch

# linear() sums split-K partials up to this many rows (its tiles < 256 branch).
PAIRED_PARTIALS_MAX_TOKENS = 2048
QKVR_PROJECTION_NAMES = (
    "wk_dv",
    "wv_dv",
    "wq_du",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
)
# At or below this token count, the relative logits use a strided-batched matmul.
_REL_PROJ_MATMUL_MAX_T = 48


class AttentionSources(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor


def _stacked(sources: AttentionSources) -> torch.Tensor:
    """torch.cat(sources) without a copy when the sources are adjacent in memory."""
    q = sources.q
    storage = q.untyped_storage().data_ptr()
    adjacent = all(
        x.is_contiguous()
        and x.shape == q.shape
        and x.dtype == q.dtype
        and x.untyped_storage().data_ptr() == storage
        and x.data_ptr() == q.data_ptr() + i * q.nbytes
        for i, x in enumerate(sources)
    )
    if adjacent and q.ndim == 2:
        return q.as_strided((3 * q.shape[0], q.shape[1]), q.stride())
    return torch.cat(sources)


class QKL2Clip(nn.Module):
    """Scale vectors down to a maximum L2 norm, then by an optional learned scale."""

    def __init__(
        self, dim: int, threshold: float, eps: float, num_heads: int, learnable_scale: bool
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.eps = eps
        self.scale = (
            nn.Parameter(torch.empty(num_heads, dim), requires_grad=False)
            if learnable_scale
            else None
        )
        if self.scale is not None:
            shard_on_load(self.scale, dim=0)

    def forward(self, x: torch.Tensor, *, output_scale: torch.Tensor | None = None) -> torch.Tensor:
        output = qk_l2_clip_fwd_cutedsl(
            x, self.threshold, self.eps, scale=self.scale, output_scale=output_scale
        )
        return output.view(x.shape)


class RelLogitsProj(nn.Module):
    """Project relative-position features to one attention bias per distance."""

    def __init__(self, d_rel: int, rel_extent: int) -> None:
        super().__init__()
        self.proj = nn.Parameter(torch.empty(d_rel, rel_extent), requires_grad=False)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """``einsum("thd,de->the", r, proj)`` without its slow copy of a strided r."""
        if not r.is_contiguous():
            if r.shape[0] <= _REL_PROJ_MATMUL_MAX_T:
                return r @ self.proj  # zero-copy strided-batched GEMM over t
            rows, inner = r.shape[0], r.shape[1] * r.shape[2]
            if (
                r.dtype == torch.bfloat16
                and r.stride(-1) == 1
                and r.stride(-2) == r.shape[-1]
                and inner % 8 == 0
                and r.data_ptr() % 16 == 0
                and (r.stride(0) * 2) % 16 == 0
            ):
                r2d = torch.as_strided(r, (rows, inner), (r.stride(0), 1))
                r = row_compact_bf16(r2d).view(r.shape)
        return torch.einsum("thd,de->the", r, self.proj)


class Inkling2Attention(nn.Module):
    def __init__(
        self, config: PretrainedConfig, layer_id: int, is_local: bool, prefix: str = ""
    ) -> None:
        super().__init__()
        self.is_local = is_local
        num_total_heads = config.swa_num_attention_heads if is_local else config.num_attention_heads
        num_total_kv_heads = (
            config.swa_num_key_value_heads if is_local else config.num_key_value_heads
        )
        # The heads of this rank.
        tp_size = get_tp_info().size
        self.num_heads = divide(num_total_heads, tp_size)
        self.num_kv_heads = divide(num_total_kv_heads, tp_size)
        self.head_dim = config.swa_head_dim if is_local else config.head_dim
        self.d_rel = config.d_rel
        rel_extent = config.sliding_window_size if is_local else config.rel_extent
        self.log_scaling_n_floor = config.log_scaling_n_floor
        self.log_scaling_alpha = config.log_scaling_alpha
        # The K, V, Q, R, gate and sink rows of the packed projection.
        self.split_sizes = [
            self.num_kv_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
            self.num_heads * self.head_dim,
            self.num_heads * self.d_rel,
            self.num_heads * self.head_dim,
            self.num_heads,
        ]
        # The kernels take widths that are multiples of 8.
        padding = -sum(self.split_sizes) % 8
        if padding:
            self.split_sizes.append(padding)
        if (
            self.head_dim != 128
            or self.d_rel != 16
            or rel_extent % 128
            or self.num_kv_heads & (self.num_kv_heads - 1)
        ):
            raise ValueError("The Inkling2 decode kernels do not support this attention config")
        self.kvqr = MergedColumnParallelLinear(
            config.hidden_size,
            [size * tp_size for size in self.split_sizes],
            bias=False,
            prefix=add_prefix("kvqr", prefix),
        )
        if padding:
            self.kvqr.weight.data[-padding:].zero_()
        self.wo_ud = RowParallelLinear(
            self.head_dim * num_total_heads,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("wo_ud", prefix),
        )
        self.rel_logits_proj = RelLogitsProj(self.d_rel, rel_extent)
        qk_threshold = config.qk_l2_clip_threshold
        self.q_l2_clip = QKL2Clip(self.head_dim, qk_threshold, 1e-6, self.num_heads, True)
        self.k_l2_clip = QKL2Clip(self.head_dim, qk_threshold, 1e-6, self.num_kv_heads, False)
        self.rel_l2_clip = QKL2Clip(
            self.d_rel, config.rel_l2_clip_threshold, 1e-6, self.num_heads, True
        )
        self.v_norm = RMSNorm(self.head_dim, config.rms_norm_eps, elementwise_affine=False)

        def short_conv(sconv_type: SconvType) -> ShortConvolution:
            return ShortConvolution(
                self.head_dim * self.num_kv_heads,
                config.conv_kernel_size,
                sconv_type,
                is_dynamic=not is_local,
                dynamic_input_size=config.hidden_size,
                n_heads=self.num_kv_heads,
                sharded=True,
            )

        self.k_sconv = short_conv(SconvType.K)
        self.v_sconv = short_conv(SconvType.V)
        self.attn = AttentionLayer(
            layer_id,
            num_total_heads,
            num_total_kv_heads,
            self.head_dim,
            # Inkling's window counts the current token.
            sliding_window_size=config.sliding_window_size - 1 if is_local else -1,
        )

    def _prologue(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        r: torch.Tensor,
        sources: AttentionSources,
        forward_batch: ForwardBatch,
        cache_layer_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prefill: return Q, the convolved K and V, and the relative position bias."""
        tokens = q.shape[0]
        k = self.k_sconv(
            k,
            forward_batch,
            cache_layer_id=cache_layer_id,
            dynamic_input=None if self.is_local else sources.k,
        )
        v = self.v_sconv(
            v,
            forward_batch,
            cache_layer_id=cache_layer_id,
            dynamic_input=None if self.is_local else sources.v,
        )
        tau = (
            None
            if self.is_local
            else compute_log_scaling_tau(
                forward_batch.positions, self.log_scaling_n_floor, self.log_scaling_alpha
            )
        )
        q = self.q_l2_clip(q.reshape(tokens, self.num_heads, self.head_dim), output_scale=tau)
        k = self.k_l2_clip(k.reshape(tokens, self.num_kv_heads, self.head_dim))
        v = self.v_norm(v.reshape(tokens, self.num_kv_heads, self.head_dim))
        r = self.rel_l2_clip(r.reshape(tokens, self.num_heads, self.d_rel), output_scale=tau)
        return q, k, v, self.rel_logits_proj(r)

    def _decode_prologue(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        r: torch.Tensor,
        sources: AttentionSources,
        forward_batch: ForwardBatch,
        cache_layer_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """_prologue in one kernel."""
        k_dynamic = v_dynamic = None
        if not self.is_local:
            k_source, v_source = sources.k.to(k.dtype), sources.v.to(v.dtype)
            k_proj, v_proj = self.k_sconv.weight_proj, self.v_sconv.weight_proj
            if (
                uses_k_groups(k_source, k_proj, partials=True)
                and k_source.shape[0] <= PAIRED_PARTIALS_MAX_TOKENS
                and k_source.stride() == v_source.stride()
            ):
                k_dynamic, v_dynamic = linear_k_group_partials_pair(
                    k_source, k_proj, v_source, v_proj
                )
            else:
                k_dynamic = linear(k_source, k_proj)
                v_dynamic = linear(v_source, v_proj)
        return attention_prologue(
            q,
            k,
            v,
            r,
            self.num_heads,
            self.num_kv_heads,
            self.d_rel,
            self.num_heads // self.num_kv_heads,
            self.k_sconv.kernel_weight(),
            self.v_sconv.kernel_weight(),
            self.k_sconv._sconv_cache(cache_layer_id),
            self.v_sconv._sconv_cache(cache_layer_id),
            forward_batch.sconv_metadata.precomputed,
            self.q_l2_clip.scale,
            self.rel_l2_clip.scale,
            self.rel_logits_proj.proj,
            # The batch's own lengths are not at a fixed address when a decode graph replays.
            forward_batch.attn_metadata.cache_seqlens,
            self.is_local,
            self.q_l2_clip.threshold,
            self.rel_l2_clip.threshold,
            self.q_l2_clip.eps,
            self.v_norm.eps,
            k_dynamic=k_dynamic,
            v_dynamic=v_dynamic,
            positions=None if self.is_local else forward_batch.positions,
            tau_floor=self.log_scaling_n_floor,
            tau_alpha=self.log_scaling_alpha,
        )

    def _project_sources(self, sources: AttentionSources) -> tuple[torch.Tensor, ...]:
        """Return Q, K, V, R, gate and sinks, each projected from its own source."""
        if sources.q is sources.k is sources.v:
            k, v, q, r, gate, sinks, *_ = self.kvqr(sources.q)[0].split(self.split_sizes, dim=-1)
            return q, k, v, r, gate, sinks
        q_proj, k_proj, v_proj = (
            projected.split(self.split_sizes, dim=-1)
            for projected in self.kvqr(_stacked(sources))[0].chunk(3)
        )
        _, _, q, r, gate, sinks, *_ = q_proj
        return q, k_proj[0], v_proj[1], r, gate, sinks

    def forward(
        self,
        hidden_states: torch.Tensor | AttentionSources,
        forward_batch: ForwardBatch,
        *,
        cache_layer_id: int,
    ) -> torch.Tensor:
        sources = (
            AttentionSources(hidden_states, hidden_states, hidden_states)
            if isinstance(hidden_states, torch.Tensor)
            else hidden_states
        )
        q, k, v, r, gate, sinks = self._project_sources(sources)
        if forward_batch.is_decode:
            q, k, v, rel_bias = self._decode_prologue(
                q, k, v, r, sources, forward_batch, cache_layer_id
            )
            output = self.attn.forward_rel_bias(
                q,
                k,
                v,
                rel_bias,
                cache_layer_id=cache_layer_id,
                decode_epilogue=partial(combine_gate_sink, gate=gate, sinks=sinks),
            )
        else:
            dtype = q.dtype
            q, k, v, rel_bias = self._prologue(q, k, v, r, sources, forward_batch, cache_layer_id)
            output, lse = self.attn.forward_rel_bias(
                q, k, v, rel_bias, cache_layer_id=cache_layer_id
            )
            output = gate_sink(output.reshape(q.shape[0], -1), gate, lse, sinks, output_dtype=dtype)
        return self.wo_ud(output)[0]
