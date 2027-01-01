# Adapted from SGLang main (833eee79): python/sglang/srt/mem_cache/prefill_budget.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Ported: the SWA token estimate, which PrefillAdder applies as SWAPrefillBudget does,
# the decode projection, and the token offsets of the fixed-pool PrefillBudget.
# Removed features: host cache hits, state slots, request rows, context-parallel padding,
# load-back, the chained and per-request-ring budgets, and the SWAPrefillBudget class.
# Global context: PrefillBudget reads the CacheManager, where SGLang reads the allocator
# and the tree cache.

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Hashable, NamedTuple, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from loopsgl.managers.scheduler_components.cache import CacheManager


def estimate_swa_kv_tokens(
    extend_input_len: int,
    max_new_tokens: int,
    *,
    sliding_window_size: int | None,
    page_size: int,
    allocation_limit: int | None = None,
) -> int:
    """Peak SWA reservation for one prefill/decode request."""
    if sliding_window_size is None or sliding_window_size <= 0:
        reserved = extend_input_len + max_new_tokens + page_size
    else:
        allocated = (
            extend_input_len
            if allocation_limit is None
            else min(extend_input_len, allocation_limit)
        )
        allocated_tail = max(allocated - sliding_window_size, 0)
        # Reserve the uncached tail plus decode headroom, capped at the window.
        # Including the extension also keeps the reservation large enough for
        # this pass's prefill allocation.
        reserved = (
            allocated_tail + min(extend_input_len + max_new_tokens, sliding_window_size) + page_size
        )
    return reserved


class DecodingRequest(NamedTuple):
    # Tokens it still decodes, exactly. One at or below zero (done, or not
    # projected) is left out of the projection and frees nothing.
    tokens_left: float
    # Tokens only it holds, freed when it finishes: its prompt past
    # ``prefix_path`` and its output so far.
    private_tokens: int
    # The tree nodes its lock holds, (node, tokens), root first. A node several
    # requests hold is counted once and freed when its last user finishes.
    prefix_path: Tuple[Tuple[Hashable, int], ...] = ()


class DecodeProjection(NamedTuple):
    """Every request in ``requests`` with tokens left, the candidate included,
    decodes to its end with ``reserve_tokens`` to spare, beside
    ``paged_input``; ``upfront_tokens`` (decodes not projected) are charged
    from the start. The peak is scaled by ``headroom``.

    Tokens only grow until a request finishes, so memory peaks just before a
    finish: checking each finish is exact."""

    requests: Sequence[DecodingRequest]
    paged_input: int
    reserve_tokens: int
    upfront_tokens: float = 0
    headroom: float = 1.0

    @classmethod
    def at_once(
        cls,
        decode_tokens: float,
        *,
        paged_input: int,
        reserve_tokens: int,
        headroom: float = 1.0,
    ) -> "DecodeProjection":
        """Every decode charged upfront: ``decode_tokens`` sums each exact
        request's tokens left and reserve, and the upfront tokens. No
        projection of those requests at the same headroom peaks higher."""
        return cls([], paged_input, reserve_tokens, decode_tokens, headroom)

    def peak_tokens(self) -> float:
        """The most tokens the decodes add beyond what is held now, reserve
        included, times ``headroom``; requests finish fewest tokens left
        first."""
        finishes = sorted(
            (r for r in self.requests if r.tokens_left > 0),
            key=lambda r: r.tokens_left,
        )
        # A node a request that does not decode holds is never freed here.
        held = {node for r in self.requests if r.tokens_left <= 0 for node, _ in r.prefix_path}
        last_user: Dict[Hashable, Tuple[int, int]] = {}
        for i, r in enumerate(finishes):
            for node, tokens in r.prefix_path:
                if node not in held:
                    last_user[node] = (i, tokens)
        released = [0] * len(finishes)
        for i, tokens in last_user.values():
            released[i] += tokens
        peak, freed = 0, 0
        for i, r in enumerate(finishes):
            # tokens_left is conservative: the last token is never stored.
            num_decoding = len(finishes) - i
            stage = (r.tokens_left + self.reserve_tokens) * num_decoding - freed
            peak = max(peak, stage)
            freed += r.private_tokens + released[i]
        return self.headroom * (self.upfront_tokens + peak)


class PrefillBudget:
    """Fixed token pool. Offsets include pending allocations and decode headroom."""

    def __init__(self, cache_manager: CacheManager) -> None:
        self.cache_manager = cache_manager
        self.page_size = cache_manager.page_size
        self.total_offset: float = 0
        self.current_offset = 0

    def ceil_paged_tokens(self, tokens: int) -> int:
        return -(-tokens // self.page_size) * self.page_size

    def _available_and_evictable(self) -> int:
        # With hybrid SWA memory this is the full pool, as in SWAPrefillBudget.
        return self.cache_manager.available_size

    @property
    def remaining_total(self) -> float:
        return self._available_and_evictable() - self.total_offset

    @property
    def remaining_current(self) -> int:
        return self._available_and_evictable() - self.current_offset

    def has_capacity(self) -> bool:
        return self.remaining_total > 0 and self.remaining_current > 0

    def _future_fits(
        self, total_tokens: int, decode_projection: Optional[DecodeProjection]
    ) -> bool:
        """Whether ``total_tokens`` fit beside every decode: all charged at
        once, or, with ``decode_projection``, finishing one after another."""
        if decode_projection is None:
            return total_tokens < self.remaining_total
        return (
            decode_projection.paged_input + decode_projection.peak_tokens() < self.remaining_current
        )

    def available_chunk_tokens(self, chunk_limit: int) -> int | None:
        available = min(
            chunk_limit,
            int(self.remaining_total),
        )
        # Park the continuation rather than take running decodes' headroom.
        return available if available > 0 else None

    def reserve(self, extend_input_len: int, max_new_tokens: int) -> None:
        """Charge one admitted chunk or request."""
        extend_input_len = self.ceil_paged_tokens(extend_input_len)
        immediate = extend_input_len + self.page_size
        self.total_offset += immediate + max_new_tokens
        self.current_offset += immediate
