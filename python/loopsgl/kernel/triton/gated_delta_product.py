# Adapted from vLLM pull request 69214 (commit 46aa641c55ba7f2462039409f367bfa9d524805c):
# vllm/model_executor/layers/mamba/ops/gated_delta_product.py
# Copyright contributors to the vLLM project.
# Licensed under the Apache License, Version 2.0. See LICENSES/vllm.txt.
"""Fused recurrent (decode / speculative verify) kernel for the gated delta product.

One launch per layer runs, per token and value head, the ``M`` delta-rule steps of the
gated delta product in registers: L2-normalized keys and query, ``beta = sigmoid(b)``
per step, decay ``exp(-exp(A_log) * softplus(a + dt_bias))`` on the first step only, and
the query read after the last step; it writes only the token's output row.

Contract:

* conv output row layout: ``[value_0 .. value_{M-1} | key_0 .. key_{M-1} | query]`` with
  ``value_s`` ``HV*V`` and ``key_s`` / ``query`` ``H*K`` elements (value head ``hv``
  uses key group ``hv // (HV // H)``); ``b`` is ``[T, M*HV]`` (step major), ``a`` is
  ``[T, HV]``.
* state: initial state from slot ``indices[seq, num_accepted-1]`` (column 0 without
  ``num_accepted_tokens``); after real token ``t`` the state is stored to slot
  ``indices[seq, t]`` unless that slot is the null slot 0.
* sequences whose initial slot is null get zero output rows; rows beyond the last
  sequence (CUDA graph padding) are not written, so ``out`` must be zero-initialized.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit
def fused_recurrent_gated_delta_product_kernel(
    conv_out,
    b,
    a,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    stride_conv_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_o_tok: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    M: tl.constexpr,  # Householder sub-steps per real token
    H: tl.constexpr,  # key/query groups
    HV: tl.constexpr,  # value heads
    K: tl.constexpr,  # state (key) dim
    V: tl.constexpr,  # head (value) dim
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
):
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n.to(tl.int64)
        T = 1
    if T == 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    VDIM: tl.constexpr = HV * V
    KDIM: tl.constexpr = H * K

    if IS_SPEC_DECODING:
        i_t0 = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    else:
        i_t0 = 0
    state_idx = tl.load(
        ssm_state_indices + i_n * stride_indices_seq + i_t0 * stride_indices_tok
    ).to(tl.int64)

    if state_idx <= 0:
        # NULL slot: the kernel skips this sequence; keep its output rows defined.
        zero = tl.zeros([BV], dtype=tl.float32).to(o.dtype.element_ty)
        for t in range(0, T):
            p_o = o + (bos + t) * stride_o_tok + i_hv * V + o_v
            tl.store(p_o, zero, mask=mask_v)
        return

    p_h0 = h0 + state_idx * stride_state_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    neg_A = -tl.exp(A_log_val)

    for t in range(0, T):
        tok = bos + t
        p_conv = conv_out + tok * stride_conv_tok
        # decay on the first sub-step only
        a_val = tl.load(a + tok * stride_a_tok + i_hv).to(tl.float32)
        x = a_val + dt_bias_val
        softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
        g_val = neg_A * softplus_x
        b_h *= tl.exp(g_val)

        for s in tl.static_range(M):
            b_v = tl.load(p_conv + s * VDIM + i_hv * V + o_v, mask=mask_v, other=0).to(tl.float32)
            b_k = tl.load(p_conv + M * VDIM + s * KDIM + i_h * K + o_k, mask=mask_k, other=0).to(
                tl.float32
            )
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            beta_val = tl.sigmoid(tl.load(b + tok * stride_b_tok + s * HV + i_hv).to(tl.float32))
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= beta_val
            b_h += b_v[:, None] * b_k[None, :]

        # output of the last sub-step with the (normalised, scaled) query
        b_q = tl.load(p_conv + M * VDIM + M * KDIM + i_h * K + o_k, mask=mask_k, other=0).to(
            tl.float32
        )
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale
        b_o = tl.sum(b_h * b_q[None, :], 1)
        p_o = o + tok * stride_o_tok + i_hv * V + o_v
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # post-token state -> this real token's slot (skip NULL)
        final_idx = tl.load(
            ssm_state_indices + i_n * stride_indices_seq + t * stride_indices_tok
        ).to(tl.int64)
        if final_idx > 0:
            p_ht = (
                ht + final_idx * stride_state_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            )
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        # Match the state store/reload between ordinary one-token decode steps.
        # Verification must use the same precision at every token boundary.
        b_h = b_h.to(ht.dtype.element_ty).to(tl.float32)


def fused_recurrent_gated_delta_product(
    conv_out: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    out: torch.Tensor,
    *,
    num_householder: int,
    num_groups: int,
    num_heads: int,
    state_dim: int,
    head_dim: int,
    ssm_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    scale: float | None = None,
) -> None:
    """Run the kernel in place: state in ``ssm_state``, output rows in ``out`` (see the
    module docstring for the contract).

    conv_out: [T, M*HV*V + (M+1)*H*K]; b: [T, M*HV]; a: [T, HV]; out: [T, HV, V]. Rows
    beyond the last sequence are padding: not read, and their outputs not written.
    ssm_state_indices: [N] (one token per sequence, cu_seqlens None) or [N, W]. Slots of
    different sequences must differ, except for the null slot.
    num_accepted_tokens: [N], at least 1 for every sequence, also for those on the null slot.
    """
    M, H, HV, K, V = num_householder, num_groups, num_heads, state_dim, head_dim
    T = conv_out.shape[0]
    assert conv_out.shape[1] == M * HV * V + (M + 1) * H * K, conv_out.shape
    assert conv_out.stride(1) == 1 and b.stride(1) == 1 and a.stride(1) == 1
    assert out.shape[0] >= T and out.shape[1:] == (HV, V) and out.is_contiguous()
    assert ssm_state.shape[1:] == (HV, V, K) and ssm_state[0].is_contiguous()
    N = T if cu_seqlens is None else cu_seqlens.shape[0] - 1
    if ssm_state_indices.ndim == 1:
        stride_seq, stride_tok = ssm_state_indices.stride(0), 0
    else:
        stride_seq, stride_tok = ssm_state_indices.stride()
    if scale is None:
        scale = K**-0.5
    BK = triton.next_power_of_2(K)
    assert triton.cdiv(K, BK) == 1
    # Value-dim tile: one tile per head for single-token decode; multi-token rows
    # (speculative verify) run their tokens serially per program, so narrower tiles
    # trade state width for more programs except near 16-32 sequences (measured on
    # 96 heads x 32 values x 64 keys, m=3).
    BV = min(triton.next_power_of_2(V), 32)
    if cu_seqlens is not None:
        BV = min(BV, 8 if N <= 2 else 32 if 12 < N <= 32 else 16)
    NV = triton.cdiv(V, BV)
    if N == 0:
        return
    # Sequences x heads on grid axis 0: axis 1 is limited to 65535 blocks.
    grid = (N * HV, NV)
    fused_recurrent_gated_delta_product_kernel[grid](
        conv_out,
        b,
        a,
        A_log,
        dt_bias,
        out,
        ssm_state,
        ssm_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        scale,
        stride_conv_tok=conv_out.stride(0),
        stride_b_tok=b.stride(0),
        stride_a_tok=a.stride(0),
        stride_o_tok=out.stride(0),
        stride_state_slot=ssm_state.stride(0),
        stride_indices_seq=stride_seq,
        stride_indices_tok=stride_tok,
        M=M,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        SOFTPLUS_THRESHOLD=20.0,
        num_warps=1,
        num_stages=3,
    )


@triton.jit
def gated_group_rms_norm_kernel(
    x,
    z,
    weight,
    out,
    stride_x_row,
    stride_z_row,
    stride_out_row,
    eps,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (row, group): out = rms_norm(x * silu(z)) * weight over the group.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * GROUP + tl.arange(0, BLOCK)
    mask = tl.arange(0, BLOCK) < GROUP
    b_x = tl.load(x + row * stride_x_row + cols, mask=mask, other=0).to(tl.float32)
    b_z = tl.load(z + row * stride_z_row + cols, mask=mask, other=0).to(tl.float32)
    b_y = b_x * b_z * tl.sigmoid(b_z)
    rstd = tl.rsqrt(tl.sum(b_y * b_y) / GROUP + eps)
    b_w = tl.load(weight + cols, mask=mask, other=0).to(tl.float32)
    p_out = out + row * stride_out_row + cols
    tl.store(p_out, (b_y * rstd * b_w).to(p_out.dtype.element_ty), mask=mask)


def gated_group_rms_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    group_size: int,
) -> None:
    """``out = rms_norm(x * silu(z)) * weight`` over groups of ``group_size`` channels
    (the gated output norm of the gated delta product, ``norm_before_gate=False``).

    x, z, out: [T, D] with unit column stride (``z`` may be a column slice of a wider
    projection); weight: [D].
    """
    num_rows, dim = x.shape
    assert dim % group_size == 0, (dim, group_size)
    assert x.stride(1) == z.stride(1) == out.stride(1) == 1
    if num_rows == 0:
        return
    gated_group_rms_norm_kernel[(num_rows, dim // group_size)](
        x,
        z,
        weight,
        out,
        x.stride(0),
        z.stride(0),
        out.stride(0),
        eps,
        GROUP=group_size,
        BLOCK=triton.next_power_of_2(group_size),
        num_warps=4,
    )
