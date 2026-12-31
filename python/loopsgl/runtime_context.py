# Adapted from SGLang v0.5.20: python/sglang/srt/runtime_context.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: only the tensor-parallel fields that ported layers and models read.

"""Parallel sizes and ranks in SGLang's runtime-context interface."""

from __future__ import annotations

from dataclasses import dataclass

from loopsgl.distributed import get_tp_info


@dataclass(frozen=True)
class ParallelContext:
    """Ranks and sizes of the parallel groups that ported SGLang code reads.

    Attention and MoE share the tensor-parallel group, and experts are never split across ranks.
    Reading a field that SGLang has and this view lacks raises AttributeError.
    """

    tp_rank: int
    tp_size: int
    attn_tp_rank: int
    attn_tp_size: int
    moe_tp_rank: int
    moe_tp_size: int
    moe_ep_size: int = 1


def get_parallel() -> ParallelContext:
    info = get_tp_info()
    return ParallelContext(
        tp_rank=info.rank,
        tp_size=info.size,
        attn_tp_rank=info.rank,
        attn_tp_size=info.size,
        moe_tp_rank=info.rank,
        moe_tp_size=info.size,
    )


__all__ = ["ParallelContext", "get_parallel"]
