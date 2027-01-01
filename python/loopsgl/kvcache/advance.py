# Adapted from SGLang main (833eee79): python/sglang/srt/mem_cache/kv/advance.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Only the branch without prefix sharing is ported: the radix cache keeps the single full-layer
# layout. Removed features: retain floors, replay tails, context-parallel sharding and the
# request-window shield (cache_protected_len is zero without prefix sharing).

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from loopsgl.core import Req
    from loopsgl.kvcache.allocator import SWATokenToKVPoolAllocator


def retire_window_rows(
    req: Req,
    pre_len: int,
    *,
    sliding_window_size: int,
    page_size: int,
    req_to_token: torch.Tensor,
    token_to_kv_pool_allocator: SWATokenToKVPoolAllocator,
    eviction_interval: int = 1,
) -> None:
    """Free the SWA rows of a request that fell out of its window since its cursor.

    A query at position pre_len attends to sliding_window_size preceding tokens, so rows below
    pre_len - sliding_window_size are dead; the cursor moves to that boundary, floored to a page.
    """
    if not req.kv.holds_kv:
        return

    evicted_seqlen = req.kv.swa_evicted_seqlen
    if pre_len - sliding_window_size < evicted_seqlen + eviction_interval:
        return

    # Without prefix sharing nothing enters a tree: evict up to the window
    # (the trailing floor keeps it page-aligned).
    evict_threshold = pre_len - sliding_window_size
    new_evicted_seqlen = max(evicted_seqlen, evict_threshold)

    if page_size > 1:
        new_evicted_seqlen = (new_evicted_seqlen // page_size) * page_size

    if new_evicted_seqlen > evicted_seqlen:
        free_slots = req_to_token[req.kv.req_pool_idx, evicted_seqlen:new_evicted_seqlen]
        token_to_kv_pool_allocator.free_swa_segment(free_slots, start_pos=evicted_seqlen)
        req.kv.swa_evicted_seqlen = new_evicted_seqlen
