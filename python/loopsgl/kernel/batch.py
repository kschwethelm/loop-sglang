# Request-table assignment adapted from SGLang's srt/mem_cache/allocation.py.
# Copyright 2023-2024 SGLang Team.
# Licensed under the Apache License, Version 2.0.
# See LICENSES/sglang.txt in the repository root.

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from loopsgl.core import ForwardBatch

# The scans over a batch specialize on this width.
_MIN_BATCH_SCAN_WIDTH = 64


def batch_scan_width(bs: int) -> int:
    return max(triton.next_power_of_2(bs), _MIN_BATCH_SCAN_WIDTH)


# The offsets are rows of one tensor and the locations are slices, so their alignment varies with
# the batch. Specializing on it would build new kernel variants while serving.
@triton.jit(
    do_not_specialize_on_alignment=[
        "req_pool_indices",
        "start_offset",
        "end_offset",
        "out_cache_loc",
    ]
)
def assign_req_to_token_pool(
    req_pool_indices,
    req_to_token,
    start_offset,
    end_offset,
    out_cache_loc,
    pool_len: tl.constexpr,
    bs_upper: tl.constexpr,
):
    BLOCK_SIZE: tl.constexpr = 32
    pid = tl.program_id(axis=0)
    kv_start = tl.load(start_offset + pid)
    kv_end = tl.load(end_offset + pid)
    token_pool = req_to_token + tl.load(req_pool_indices + pid).to(tl.int64) * pool_len

    length_offset = tl.arange(0, bs_upper)
    start = tl.load(start_offset + length_offset, mask=length_offset < pid, other=0)
    end = tl.load(end_offset + length_offset, mask=length_offset < pid, other=0)
    out_offset = tl.sum(end - start, axis=0)
    out_cache_ptr = out_cache_loc + out_offset

    save_offset = tl.arange(0, BLOCK_SIZE) + kv_start
    load_offset = tl.arange(0, BLOCK_SIZE)
    for _ in range(tl.cdiv(kv_end - kv_start, BLOCK_SIZE)):
        mask = save_offset < kv_end
        data = tl.load(out_cache_ptr + load_offset, mask=mask)
        tl.store(token_pool + save_offset, data, mask=mask)
        save_offset += BLOCK_SIZE
        load_offset += BLOCK_SIZE


def assign_req_to_token_pool_func(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    batch_size: int,
) -> None:
    """Assign allocated token locations using one offset range per request."""
    assert req_to_token.stride(1) == 1
    if batch_size:
        assign_req_to_token_pool[(batch_size,)](
            req_pool_indices,
            req_to_token,
            start_offset,
            end_offset,
            out_cache_loc,
            req_to_token.stride(0),
            batch_scan_width(batch_size),
        )


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "extend_lens", "req_pool_indices"])
def _prepare_batch_inputs(
    seq_lens,
    extend_lens,
    req_pool_indices,
    page_table,
    page_table_stride: tl.constexpr,
    positions,
    req_mapping,
    out_loc,
    IS_DECODE: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    req = tl.program_id(0)
    query_len = tl.load(extend_lens + req)
    token_start = tl.program_id(1) * BLOCK_TOKENS
    if token_start >= query_len:
        return
    if IS_DECODE:
        offset = req
    else:
        reqs = tl.arange(0, BLOCK_REQS)
        lengths = tl.load(extend_lens + reqs, mask=(reqs < req), other=0)
        offset = tl.sum(lengths)
    tokens = token_start + tl.arange(0, BLOCK_TOKENS)
    mask = tokens < query_len
    row = tl.load(req_pool_indices + req).to(tl.int64)
    pos = tl.load(seq_lens + req) - query_len + tokens
    loc = tl.load(page_table + row * page_table_stride + pos, mask=mask, other=0)
    tl.store(positions + offset + tokens, pos, mask=mask)
    tl.store(req_mapping + offset + tokens, row, mask=mask)
    tl.store(out_loc + offset + tokens, loc, mask=mask)


def prepare_batch_inputs(
    batch: ForwardBatch, page_table: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build flattened query positions and KV locations from GPU batch state."""
    num_tokens = sum(batch.extend_lens_cpu)
    positions = torch.empty(num_tokens, dtype=torch.int32, device=page_table.device)
    req_mapping = torch.empty_like(positions)
    out_loc = torch.empty_like(positions)
    _prepare_batch_inputs[(batch.padded_size, triton.cdiv(max(batch.extend_lens_cpu), 256))](
        batch.seq_lens,
        batch.extend_lens,
        batch.req_pool_indices,
        page_table,
        page_table.stride(0),
        positions,
        req_mapping,
        out_loc,
        IS_DECODE=batch.is_decode,
        # Decode does not scan the batch.
        BLOCK_REQS=1 if batch.is_decode else batch_scan_width(batch.padded_size),
        BLOCK_TOKENS=256,
    )
    batch.positions = positions
    batch.out_loc = out_loc
    return req_mapping, positions


@triton.jit(do_not_specialize_on_alignment=["rows", "positions", "output"])
def _load_token_ids(
    token_pool, rows, positions, output, num_tokens, stride: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < num_tokens
    row = tl.load(rows + index, mask=mask, other=0).to(tl.int64)
    token = tl.load(token_pool + row * stride + tl.load(positions + index, mask=mask, other=0))
    tl.store(output + index, token, mask=mask)


def load_token_ids(
    token_pool: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Return token_pool[rows, positions] for int32 indices, in one launch."""
    output = torch.empty_like(positions)
    if len(positions):
        _load_token_ids[(triton.cdiv(len(positions), 128),)](
            token_pool, rows, positions, output, len(positions), token_pool.stride(0), BLOCK=128
        )
    return output


@triton.jit(do_not_specialize_on_alignment=["rows", "positions", "tokens"])
def _store_token_ids(
    token_pool, rows, positions, tokens, num_tokens, stride: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < num_tokens
    row = tl.load(rows + index, mask=mask, other=0).to(tl.int64)
    position = tl.load(positions + index, mask=mask, other=-1)
    token = tl.load(tokens + index, mask=mask, other=0)
    tl.store(token_pool + row * stride + position, token, mask=position >= 0)


def store_token_ids(
    token_pool: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor, tokens: torch.Tensor
) -> None:
    """Assign token_pool[rows, positions] = tokens in one launch, skipping negative positions."""
    assert tokens.dtype == rows.dtype == positions.dtype == torch.int32
    # The kernel reads its inputs with a stride of one.
    assert all(t.is_contiguous() for t in (rows, positions, tokens))
    if len(tokens):
        _store_token_ids[(triton.cdiv(len(tokens), 128),)](
            token_pool, rows, positions, tokens, len(tokens), token_pool.stride(0), BLOCK=128
        )
