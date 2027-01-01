from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _zero_padding_rows_kernel(
    output,
    lse,
    cu_seqlens_q,
    num_req,
    row_size,
    heads,
    lse_row_stride,
    lse_head_stride,
    BLOCK: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row < tl.load(cu_seqlens_q + num_req):
        return
    for start in range(0, row_size, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        tl.store(output + row * row_size + offsets, 0.0, mask=offsets < row_size)
    head = tl.arange(0, BLOCK_HEADS)
    tl.store(lse + row * lse_row_stride + head * lse_head_stride, 0.0, mask=head < heads)


def zero_padding_rows(output: torch.Tensor, lse: torch.Tensor, cu_seqlens_q: torch.Tensor) -> None:
    """Zero the rows of attention's output and log-sum-exp behind the last query token.

    The launch depends only on shapes, so CUDA graphs can capture it. Uninitialized rows could hold
    NaN or large values, which reach other rows through the activation quantization of the experts.
    """
    rows, heads, _ = output.shape
    assert output.is_contiguous() and lse.shape == (rows, heads)
    _zero_padding_rows_kernel[(rows,)](
        output,
        lse,
        cu_seqlens_q,
        cu_seqlens_q.numel() - 1,
        output[0].numel(),
        heads,
        lse.stride(0),
        lse.stride(1),
        BLOCK=1024,
        BLOCK_HEADS=triton.next_power_of_2(heads),
    )
