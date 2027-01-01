"""
Test that CacheManager._allocate correctly handles eviction with page_size > 1.

_allocate returns the token locations of whole pages, as the KV allocators do.
"""

from __future__ import annotations

import loopsgl.core as core
import pytest
import torch
from loopsgl.managers.scheduler_components.cache import CacheManager


@pytest.fixture(autouse=True)
def reset_global_ctx():
    """Reset global context before and after each test."""
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _make_cache_manager(num_pages: int, page_size: int) -> CacheManager:
    """Helper to create a CacheManager with radix cache on CPU."""
    page_table = torch.empty((1,))
    ctx = core.Context(page_size=page_size)
    core.set_global_ctx(ctx)
    return CacheManager(num_pages, page_size, page_table, disable_radix_cache=False)


def _insert_evictable(cm: CacheManager, input_ids: torch.Tensor, indices: torch.Tensor):
    """Insert a prefix into the radix cache so it becomes evictable."""
    cm.prefix_cache.insert_prefix(input_ids, indices)


def _assert_all_page_aligned(tensor: torch.Tensor, page_size: int, label: str = ""):
    """Assert every element in tensor is a multiple of page_size."""
    if len(tensor) == 0:
        return
    misaligned = tensor[tensor % page_size != 0]
    assert len(misaligned) == 0, (
        f"{label} contains non-page-aligned values: {misaligned.tolist()}, page_size={page_size}"
    )


def _free_page_starts(cm: CacheManager) -> torch.Tensor:
    """Return the first token location of every free page."""
    allocator = cm.token_to_kv_pool_allocator
    if cm.page_size == 1:
        return allocator.free_pages
    return allocator.free_pages * cm.page_size


def _assert_whole_pages(tokens: torch.Tensor, page_size: int) -> torch.Tensor:
    """Assert that tokens cover whole consecutive pages and return the page starts."""
    assert len(tokens) % page_size == 0
    starts = tokens[::page_size]
    _assert_all_page_aligned(starts, page_size, "page starts")
    offsets = torch.arange(page_size, dtype=tokens.dtype)
    torch.testing.assert_close(tokens.view(-1, page_size), starts.unsqueeze(1) + offsets)
    return starts


def _assert_no_overlap(pages: torch.Tensor, page_size: int):
    """Assert that page-aligned starts, when expanded, produce no overlapping ranges."""
    if len(pages) <= 1:
        return
    expanded = set()
    for p in pages.tolist():
        token_range = set(range(p, p + page_size))
        overlap = expanded & token_range
        assert len(overlap) == 0, f"Overlapping tokens: {overlap}"
        expanded.update(token_range)


@pytest.mark.parametrize("page_size", [1, 4])
def test_padding_page_is_reserved(page_size: int) -> None:
    """Real pages remain allocatable and reusable while page 0 stays reserved."""
    cm = _make_cache_manager(num_pages=4, page_size=page_size)
    assert cm.available_size == 4 * page_size
    tokens = cm._allocate(4)
    pages = _assert_whole_pages(tokens, page_size)
    torch.testing.assert_close(pages, torch.arange(1, 5, dtype=torch.int32) * page_size)
    assert tokens.min() == page_size
    assert tokens.max() == 5 * page_size - 1
    cm._free(tokens)
    cm.check_integrity()
    torch.testing.assert_close(cm._allocate(4), tokens)


class TestAllocateEvictPageAlignment:
    """Tests for _allocate handling eviction with page_size > 1."""

    def test_allocate_after_evict_returns_page_aligned(self):
        """Allocated pages after eviction must be page-aligned."""
        page_size = 4
        num_pages = 4
        cm = _make_cache_manager(num_pages, page_size)

        # Exhaust all free pages
        cm._allocate(num_pages)
        assert cm.free_size == 0

        # Insert 2 pages worth of data into the cache (evictable)
        input_ids = torch.arange(page_size * 2, dtype=torch.int32)
        # Real page table entries start at page 1.
        indices = torch.arange(page_size, page_size * 3, dtype=torch.int32)
        _insert_evictable(cm, input_ids, indices)

        # Allocate 1 page — triggers eviction
        allocated = _assert_whole_pages(cm._allocate(1), page_size)
        _assert_all_page_aligned(allocated, page_size, "allocated")
        _assert_all_page_aligned(_free_page_starts(cm), page_size, "free pages after evict")

    def test_consecutive_allocations_after_evict_no_overlap(self):
        """Multiple allocations after eviction must not produce overlapping pages."""
        page_size = 4
        num_pages = 4
        cm = _make_cache_manager(num_pages, page_size)

        # Exhaust all free pages
        cm._allocate(num_pages)

        # Insert 2 pages into cache
        input_ids = torch.arange(page_size * 2, dtype=torch.int32)
        indices = torch.arange(page_size, page_size * 3, dtype=torch.int32)
        _insert_evictable(cm, input_ids, indices)

        # Allocate 2 pages one by one
        page_a = _assert_whole_pages(cm._allocate(1), page_size)
        page_b = _assert_whole_pages(cm._allocate(1), page_size)
        all_pages = torch.cat([page_a, page_b])

        _assert_all_page_aligned(all_pages, page_size, "all_pages")
        _assert_no_overlap(all_pages, page_size)

    def test_free_pages_stay_page_aligned_after_evict(self):
        """Free pages must remain page-aligned after eviction refills them."""
        page_size = 8
        num_pages = 8
        cm = _make_cache_manager(num_pages, page_size)

        # Exhaust all free pages
        cm._allocate(num_pages)

        # Insert 4 pages worth of data (4 * 8 = 32 tokens)
        n_tokens = page_size * 4
        input_ids = torch.arange(n_tokens, dtype=torch.int32)
        # Page 0 stays reserved; cached pages start at 8, 16, 24, 32.
        indices = torch.arange(page_size, page_size + n_tokens, dtype=torch.int32)
        _insert_evictable(cm, input_ids, indices)

        # Allocate 1 page — evicts and refills the free pages
        cm._allocate(1)

        # All remaining free pages must be page-aligned
        _assert_all_page_aligned(_free_page_starts(cm), page_size, "free pages")

    def test_allocate_exact_pages_needed_from_evict(self):
        """When exactly N pages are needed, eviction must provide at least N pages."""
        page_size = 4
        num_pages = 4
        cm = _make_cache_manager(num_pages, page_size)

        # Exhaust all
        cm._allocate(num_pages)

        # Insert 3 pages into cache
        n_tokens = page_size * 3
        input_ids = torch.arange(n_tokens, dtype=torch.int32)
        indices = torch.arange(page_size, page_size + n_tokens, dtype=torch.int32)
        _insert_evictable(cm, input_ids, indices)

        # Allocate 2 pages at once — needs eviction of at least 2 pages
        allocated = _assert_whole_pages(cm._allocate(2), page_size)
        assert len(allocated) == 2
        _assert_all_page_aligned(allocated, page_size, "allocated")
        _assert_no_overlap(allocated, page_size)

    def test_token_expansion_correct_after_evict(self):
        """Eviction-allocated pages must expand to correct consecutive ranges."""
        page_size = 4
        num_pages = 4
        cm = _make_cache_manager(num_pages, page_size)

        cm._allocate(num_pages)

        # Insert 2 pages starting after reserved page 0.
        input_ids = torch.arange(page_size * 2, dtype=torch.int32)
        indices = torch.arange(page_size, page_size * 3, dtype=torch.int32)
        _insert_evictable(cm, input_ids, indices)

        # Allocate 2 pages via eviction
        tokens = cm._allocate(2)
        pages = tokens[::page_size]

        # Each page should expand to page_size consecutive tokens
        assert len(tokens) == 2 * page_size
        for i, page_start in enumerate(pages.tolist()):
            chunk = tokens[i * page_size : (i + 1) * page_size].tolist()
            expected = list(range(page_start, page_start + page_size))
            assert chunk == expected, f"Page {page_start}: got {chunk}, expected {expected}"

    def test_check_integrity_passes_after_evict_cycle(self):
        """CacheManager integrity check should pass after allocate-free-evict cycles."""
        page_size = 4
        num_pages = 8
        cm = _make_cache_manager(num_pages, page_size)

        # Allocate 2 pages (simulating a request using them)
        token_indices = cm._allocate(2)
        # 6 free pages remain

        # Insert those 2 pages into radix cache (simulating a finished request)
        n_tokens = len(token_indices)
        input_ids = torch.arange(n_tokens, dtype=torch.int32)
        _insert_evictable(cm, input_ids, token_indices)
        # Now: free=6, cache=2, total=8

        # This should not raise
        cm.check_integrity()

        # Now exhaust free slots and trigger eviction
        cm._allocate(6)
        assert cm.free_size == 0

        # Allocate 1 more page — must evict from cache
        allocated = _assert_whole_pages(cm._allocate(1), page_size)
        _assert_all_page_aligned(allocated, page_size, "allocated after evict")
        _assert_all_page_aligned(_free_page_starts(cm), page_size, "free pages after evict")


if __name__ == "__main__":
    pytest.main([__file__])
