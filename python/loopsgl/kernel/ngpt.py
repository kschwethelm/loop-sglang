"""Fused kernels for normalized-transformer (nGPT) layers.

Each program handles one row (a token, or one head of a token) in registers.
The kernels follow the rounding points of the equivalent PyTorch code: they compute in FP32 and
round to the model dtype wherever the PyTorch code materializes a model-dtype tensor.
Multiplies and adds are not contracted, and divisions round to nearest, as in PyTorch's kernels.
Results can still differ from PyTorch in the last bit through the order of the squared-sum reduction.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _div_rn(numerator, denominator):
    """Divide with IEEE round-to-nearest, as PyTorch does, instead of Triton's approximation."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[numerator, denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _unit_norm(x, eps):
    """Scale an FP32 row to unit L2 norm; masked lanes must hold zero."""
    return x * libdevice.rsqrt(tl.sum(x * x, axis=0) + eps)


@triton.jit
def _round(x, dtype: tl.constexpr):
    """Round FP32 values through a narrower dtype and back."""
    return x.to(dtype).to(tl.float32)


@triton.jit
def _l2_norm_kernel(x, out, x_stride, out_stride, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    value = tl.load(x + row * x_stride + cols, mask, 0.0).to(tl.float32)
    tl.store(out + row * out_stride + cols, _unit_norm(value, eps).to(out.dtype.element_ty), mask)


@triton.jit
def _qk_norm_kernel(
    q,
    k,
    q_scale,
    q_stride,
    k_stride,
    eps,
    NUM_QO_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    mask = cols < HEAD_DIM
    if head < NUM_QO_HEADS:
        ptr = q + token * q_stride + head * HEAD_DIM + cols
        value = _round(_unit_norm(tl.load(ptr, mask, 0.0).to(tl.float32), eps), q.dtype.element_ty)
        value = value * tl.load(q_scale + head * HEAD_DIM + cols, mask, 0.0)
        tl.store(ptr, value.to(q.dtype.element_ty), mask)
    else:
        ptr = k + token * k_stride + (head - NUM_QO_HEADS) * HEAD_DIM + cols
        value = _unit_norm(tl.load(ptr, mask, 0.0).to(tl.float32), eps)
        tl.store(ptr, value.to(k.dtype.element_ty), mask)


@triton.jit
def _sigmoid_gate_l2_norm_kernel(
    x,
    gate,
    gate_scale,
    out,
    x_stride,
    gate_stride,
    out_stride,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    logit = tl.load(gate + row * gate_stride + cols, mask, 0.0).to(tl.float32)
    logit = logit * tl.load(gate_scale + cols, mask, 0.0)
    probability = _div_rn(1.0, 1.0 + libdevice.exp(-logit))
    value = tl.load(x + row * x_stride + cols, mask, 0.0).to(tl.float32)
    value = _round(value * probability, out.dtype.element_ty)
    tl.store(out + row * out_stride + cols, _unit_norm(value, eps).to(out.dtype.element_ty), mask)


@triton.jit
def _scaled_silu_mul_l2_norm_kernel(
    gate_up,
    gate_scale,
    up_scale,
    out,
    gate_up_stride,
    out_stride,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dtype = out.dtype.element_ty
    base = gate_up + row * gate_up_stride
    gate = tl.load(base + cols, mask, 0.0).to(tl.float32)
    gate = _round(gate * tl.load(gate_scale + cols, mask, 0.0), dtype)
    up = tl.load(base + D + cols, mask, 0.0).to(tl.float32)
    up = _round(up * tl.load(up_scale + cols, mask, 0.0), dtype)
    value = _round(_div_rn(gate, 1.0 + libdevice.exp(-gate)) * up, dtype)
    tl.store(out + row * out_stride + cols, _unit_norm(value, eps).to(dtype), mask)


@triton.jit
def _residual_update_kernel(
    residual,
    update,
    rate,
    out,
    residual_stride,
    update_stride,
    out_stride,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dtype = out.dtype.element_ty
    start = tl.load(residual + row * residual_stride + cols, mask, 0.0).to(tl.float32)
    start = _round(_unit_norm(start, eps), dtype)
    end = tl.load(update + row * update_stride + cols, mask, 0.0).to(tl.float32)
    end = _round(_unit_norm(end, eps), dtype)
    value = start + tl.load(rate + cols, mask, 0.0) * (end - start)
    tl.store(out + row * out_stride + cols, _unit_norm(value, eps).to(dtype), mask)


def _launch_options(block: int) -> dict[str, object]:
    # PyTorch's elementwise kernels never fuse a multiply and an add into one rounding.
    return {
        "num_warps": 4 if block <= 1024 else 8 if block <= 4096 else 16,
        "enable_fp_fusion": False,
    }


def _check_rows(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        assert tensor.is_cuda and tensor.ndim == 2 and tensor.stride(-1) == 1


def _check_vector(vector: torch.Tensor, size: int) -> None:
    assert vector.dtype == torch.float32 and vector.is_contiguous() and vector.numel() == size


def l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Scale each row to unit L2 norm in FP32 and round to the input dtype."""
    _check_rows(x)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.shape[0]:
        block = triton.next_power_of_2(x.shape[1])
        _l2_norm_kernel[(x.shape[0],)](
            x, out, x.stride(0), out.stride(0), eps, x.shape[1], block, **_launch_options(block)
        )
    return out


def qk_l2_norm_(
    q: torch.Tensor, k: torch.Tensor, q_scale: torch.Tensor, head_dim: int, eps: float
) -> None:
    """Scale each query and key head to unit L2 norm in place, then scale queries per channel.

    The rows hold all local heads of one token and may be strided views of a fused projection.
    The query scale is FP32, flattened over heads, and applied after rounding the unit query.
    """
    _check_rows(q, k)
    assert q.shape[0] == k.shape[0] and q.dtype == k.dtype
    _check_vector(q_scale, q.shape[1])
    num_qo_heads, num_kv_heads = q.shape[1] // head_dim, k.shape[1] // head_dim
    if q.shape[0]:
        block = triton.next_power_of_2(head_dim)
        _qk_norm_kernel[(q.shape[0], num_qo_heads + num_kv_heads)](
            q,
            k,
            q_scale,
            q.stride(0),
            k.stride(0),
            eps,
            num_qo_heads,
            head_dim,
            block,
            **_launch_options(block),
        )


def sigmoid_gate_l2_norm(
    x: torch.Tensor, gate: torch.Tensor, gate_scale: torch.Tensor, eps: float
) -> torch.Tensor:
    """Multiply by `sigmoid(gate * gate_scale)`, round, and scale each row to unit L2 norm."""
    _check_rows(x, gate)
    assert gate.shape == x.shape
    _check_vector(gate_scale, x.shape[1])
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.shape[0]:
        block = triton.next_power_of_2(x.shape[1])
        _sigmoid_gate_l2_norm_kernel[(x.shape[0],)](
            x,
            gate,
            gate_scale,
            out,
            x.stride(0),
            gate.stride(0),
            out.stride(0),
            eps,
            x.shape[1],
            block,
            **_launch_options(block),
        )
    return out


def scaled_silu_mul_l2_norm(
    gate_up: torch.Tensor, gate_scale: torch.Tensor, up_scale: torch.Tensor, eps: float
) -> torch.Tensor:
    """Apply `silu(gate * gate_scale) * (up * up_scale)` and scale each row to unit L2 norm.

    Each row holds the gate half followed by the up half.
    The scaled gate, the scaled up projection, and their product are rounded to the input dtype.
    """
    _check_rows(gate_up)
    size = gate_up.shape[1] // 2
    _check_vector(gate_scale, size)
    _check_vector(up_scale, size)
    out = torch.empty((gate_up.shape[0], size), dtype=gate_up.dtype, device=gate_up.device)
    if gate_up.shape[0]:
        block = triton.next_power_of_2(size)
        _scaled_silu_mul_l2_norm_kernel[(gate_up.shape[0],)](
            gate_up,
            gate_scale,
            up_scale,
            out,
            gate_up.stride(0),
            out.stride(0),
            eps,
            size,
            block,
            **_launch_options(block),
        )
    return out


def residual_update(
    residual: torch.Tensor, update: torch.Tensor, rate: torch.Tensor, eps: float
) -> torch.Tensor:
    """Move the unit residual towards the unit update by a per-channel rate and renormalize.

    The unit residual and update are rounded to the input dtype; the interpolation stays in FP32.
    """
    _check_rows(residual, update)
    assert update.shape == residual.shape and update.dtype == residual.dtype
    _check_vector(rate, residual.shape[1])
    out = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    if residual.shape[0]:
        block = triton.next_power_of_2(residual.shape[1])
        _residual_update_kernel[(residual.shape[0],)](
            residual,
            update,
            rate,
            out,
            residual.stride(0),
            update.stride(0),
            out.stride(0),
            eps,
            residual.shape[1],
            block,
            **_launch_options(block),
        )
    return out
