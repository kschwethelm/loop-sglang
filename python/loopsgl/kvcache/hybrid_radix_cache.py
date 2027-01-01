# Adapted from SGLang v1.0.1: the full, sliding-window and Mamba components of the unified radix
# cache in python/sglang/srt/mem_cache/unified_cache/ and mem_cache/unified_radix_cache.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: one class on top of RadixPrefixCache holds the three components, and window locks
# are identified by the position where they start, which a node split does not change, where
# SGLang stamps the boundary node with a uuid.
# Removed features: the host cache, sessions, state caps per path and other eviction policies.

from __future__ import annotations

import heapq
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import List

import torch

from loopsgl.utils import align_down

from .allocator import SWATokenToKVPoolAllocator
from .base import BaseCacheHandle, InsertResult, MatchResult, SizeInfo
from .radix_cache import KEY_FN, RadixCacheHandle, RadixPrefixCache, RadixTreeNode
from .sconv_pool import SconvStatePool


class HybridRadixTreeNode(RadixTreeNode):
    """A radix node whose tokens may also own window KV, and whose end may own a state."""

    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:
        super().__init__(key_fn, tic)
        # Whether the full KV indices of this node have SWA peers. The allocator maps them.
        self.has_swa = False
        self.swa_ref_count = 0
        # The slot of the convolution states after the last token of this node.
        self.state_slot: int | None = None


@dataclass(frozen=True)
class HybridRadixCacheHandle(RadixCacheHandle):
    """A prefix whose lock covers its full KV, and its window KV from swa_lock_start on."""

    swa_lock_start: int = 0
    # Prompt tokens whose full KV is cached, beyond the reusable prefix as well.
    full_hit_len: int = 0


class HybridRadixCache(RadixPrefixCache):
    """Prefix cache for models with sliding-window layers and short convolutions.

    A prefix is reusable where a node holds the convolution states and the window behind it still
    has its SWA KV. Nodes lose their SWA KV and states before their full KV: an internal node
    then stays as a tombstone that a later insertion can refill.
    """

    def __init__(
        self,
        device: torch.device,
        allocator: SWATokenToKVPoolAllocator,
        state_pool: SconvStatePool,
        sliding_window_size: int,
    ) -> None:
        super().__init__(device)
        self.allocator = allocator
        self.state_pool = state_pool
        self.sliding_window_size = sliding_window_size
        self.root_node = HybridRadixTreeNode(self.key_fn)
        self.root_node.ref_count = 1
        # Nodes with SWA KV and nodes with states, least recently used first.
        self.swa_lru: OrderedDict[HybridRadixTreeNode, None] = OrderedDict()
        self.state_lru: OrderedDict[HybridRadixTreeNode, None] = OrderedDict()
        self.swa_evictable_size = 0
        self.swa_protected_size = 0

    @property
    def swa_size_info(self) -> SizeInfo:
        return SizeInfo(self.swa_evictable_size, self.swa_protected_size)

    # ======================= Matching and locking ========================
    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        """Return the longest prefix that a request can resume from, without splitting nodes."""
        node, matched_len = self.root_node, 0
        best_node, best_len = node, 0
        # SWA tokens that end at the current node; a window that reaches the root is complete.
        window_len: float = float("inf")
        full_hit_len = 0
        tic = time.monotonic_ns()
        while matched_len < len(input_ids):
            child = node.children.get(self.key_fn(input_ids[matched_len:]))
            if child is None:
                break
            node = child
            match_len = align_down(node.get_match_len(input_ids[matched_len:]), self.page_size)
            full_hit_len = matched_len + match_len
            node.timestamp = tic
            if match_len != node.length:
                break
            matched_len = full_hit_len
            window_len = window_len + node.length if node.has_swa else 0
            if node.state_slot is not None and window_len >= self.sliding_window_size:
                best_node, best_len = node, matched_len
        self._touch(best_node)
        handle = self._make_handle(best_node, best_len)
        return MatchResult(replace(handle, full_hit_len=full_hit_len))

    def _make_handle(self, node: HybridRadixTreeNode, cached_len: int) -> HybridRadixCacheHandle:
        lock_start = max(0, align_down(cached_len - self.sliding_window_size, self.page_size))
        return HybridRadixCacheHandle(cached_len, node, swa_lock_start=lock_start)

    def _window(self, node: HybridRadixTreeNode) -> List[HybridRadixTreeNode]:
        """The nodes from this one back that cover the sliding window."""
        nodes, covered = [], 0
        while not node.is_root() and covered < self.sliding_window_size:
            nodes.append(node)
            covered += node.length
            node = node.parent
        return nodes

    def _touch(self, node: HybridRadixTreeNode) -> None:
        """Mark what a request that resumes at this node uses as most recently used."""
        for window_node in reversed(self._window(node)):
            if window_node.has_swa:
                self.swa_lru.move_to_end(window_node)
        if node.state_slot is not None:
            self.state_lru.move_to_end(node)

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        super().lock_handle(handle, unlock)
        self._lock_window(handle, handle.cached_len, unlock)

    def _lock_window(self, handle: HybridRadixCacheHandle, stop: int, unlock: bool) -> None:
        """Lock or unlock the window KV of a prefix from its lock start up to stop.

        Nodes are split at both ends, so that a lock never holds more than the window.
        """
        start = handle.swa_lock_start
        node, end = handle.node, handle.cached_len
        while end > start:
            node_start = end - node.length
            if node_start >= stop:
                node, end = node.parent, node_start
                continue
            if end > stop:
                node, end = self._split_node(node, stop - node_start), stop
            if node_start < start:
                self._split_node(node, start - node_start)
            locked = node.swa_ref_count > 0
            node.swa_ref_count += -1 if unlock else 1
            assert node.swa_ref_count >= 0
            if node.has_swa and locked != (node.swa_ref_count > 0):
                size = node.length if unlock else -node.length
                self.swa_evictable_size += size
                self.swa_protected_size -= size
            end -= node.length
            node = node.parent
        assert end == start

    def release_window(self, handle: HybridRadixCacheHandle, start: int) -> HybridRadixCacheHandle:
        """Unlock the window KV below start, which the request no longer reads."""
        self._lock_window(handle, start, unlock=True)
        return replace(handle, swa_lock_start=start)

    # ======================= Insertion ========================
    def insert_prefix(
        self,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
        *,
        protected_len: int = 0,
        swa_evicted_seqlen: int = 0,
        state_slot: int | None = None,
    ) -> InsertResult:
        """Insert a prefix that ends at a state checkpoint, and take over its slot and SWA KV.

        The tree already owns the rows below protected_len. Rows below swa_evicted_seqlen have
        no SWA KV. The caller frees the full KV of the tokens that were cached before, whose
        SWA KV moves into a tombstone or is freed here.
        """
        insert_len = len(input_ids)
        assert insert_len % self.page_size == 0 and state_slot is not None
        assert protected_len % self.page_size == 0 and swa_evicted_seqlen % self.page_size == 0
        node, prefix_len = self._tree_walk(input_ids)
        assert prefix_len >= protected_len
        self._merge_swa(node, prefix_len, indices, max(protected_len, swa_evicted_seqlen))

        # Cut the new tokens so that a lock of this prefix holds one window, page-aligned.
        window = -(-self.sliding_window_size // self.page_size) * self.page_size
        live_start = min(max(prefix_len, swa_evicted_seqlen), insert_len)
        window_start = max(live_start, insert_len - window)
        start = prefix_len
        for end in (live_start, window_start, insert_len):
            if end == start:
                continue
            new_node = HybridRadixTreeNode(self.key_fn)
            new_node.set_key_value(input_ids[start:end], indices[start:end].clone())
            new_node.set_parent(node)
            self.evictable_size += new_node.length
            if start >= live_start:
                self._set_swa(new_node)
            node, start = new_node, end

        if node.state_slot is None:
            node.state_slot = state_slot
            self.state_lru[node] = None
        else:
            self.state_pool.free_slot(state_slot)
        self._touch(node)
        return InsertResult(prefix_len, self._make_handle(node, insert_len))

    def _merge_swa(
        self, node: HybridRadixTreeNode, end: int, indices: torch.Tensor, live_start: int
    ) -> None:
        """Move the SWA KV of duplicate rows from live_start on into tombstones, or free it."""
        while end > live_start:
            start = end - node.length
            segment_start = max(start, live_start)
            incoming = indices[segment_start:end]
            if node.has_swa:
                self.allocator.free_swa_segment(incoming, start_pos=segment_start)
            else:
                if segment_start > start:
                    self._split_node(node, segment_start - start)
                self.allocator.move_swa(incoming, node.value)
                self._set_swa(node)
            node, end = node.parent, segment_start

    def _set_swa(self, node: HybridRadixTreeNode) -> None:
        node.has_swa = True
        self.swa_lru[node] = None
        if node.swa_ref_count > 0:
            self.swa_protected_size += node.length
        else:
            self.swa_evictable_size += node.length

    def _split_node(self, node: HybridRadixTreeNode, pos: int) -> HybridRadixTreeNode:
        """Split off a parent, which shares the locks and SWA KV; the state stays at the end."""
        parent = super()._split_node(node, pos)
        parent.swa_ref_count = node.swa_ref_count
        if node.has_swa:
            parent.has_swa = True
            self.swa_lru[parent] = None
        return parent

    # ======================= Eviction ========================
    def evict(self, size: int) -> torch.Tensor:
        """Evict least recently used leaves, and return their full KV for the caller to free."""
        if size == 0:
            return self.empty_tensor
        assert size <= self.evictable_size, (
            f"Cannot evict {size}, only {self.evictable_size} is evictable"
        )
        leaves = self._collect_leave_nodes_for_evict()
        heapq.heapify(leaves)
        evicted: List[torch.Tensor] = []
        target = self.evictable_size - size
        while self.evictable_size > target:
            parent = self._evict_leaf(heapq.heappop(leaves), evicted)
            if parent.is_leaf() and parent.ref_count == 0:
                heapq.heappush(leaves, parent)
        return torch.cat(evicted)

    def evict_swa(self, size: int) -> torch.Tensor:
        """Free SWA KV of least recently used windows, and return the full KV of evicted leaves."""
        evicted: List[torch.Tensor] = []
        target = self.swa_evictable_size - size
        assert target >= 0, f"Cannot evict {size}, only {self.swa_evictable_size} is evictable"
        for node in list(self.swa_lru):
            if self.swa_evictable_size <= target:
                break
            if node.has_swa and node.swa_ref_count == 0:
                self._evict_swa_or_state(node, evicted)
        return torch.cat(evicted) if evicted else self.empty_tensor

    def evict_state(self) -> torch.Tensor | None:
        """Free the least recently used state, and return the full KV of evicted leaves."""
        if not self.state_lru:
            return None
        evicted: List[torch.Tensor] = []
        self._evict_swa_or_state(next(iter(self.state_lru)), evicted, keep_swa=True)
        return torch.cat(evicted) if evicted else self.empty_tensor

    def _evict_swa_or_state(
        self, node: HybridRadixTreeNode, evicted: List[torch.Tensor], *, keep_swa: bool = False
    ) -> None:
        """Evict an unused leaf as a whole; any other node loses its state, and its SWA KV unless
        keep_swa is set."""
        if node.is_leaf() and node.ref_count == 0:
            self._evict_leaf(node, evicted)
            return
        self._drop_state(node)
        if not keep_swa:
            self._drop_swa(node)

    def _evict_leaf(
        self, node: HybridRadixTreeNode, evicted: List[torch.Tensor]
    ) -> HybridRadixTreeNode:
        """Remove a leaf, and then its ancestors while they are leaves without a state, which
        no request can resume from. Return the remaining parent."""
        while True:
            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()
            self._drop_state(node)
            self._drop_swa(node)
            evicted.append(node.value)
            self.evictable_size -= node.length
            parent = node.parent
            del parent.children[self.key_fn(node._key)]
            if not parent.is_leaf() or parent.ref_count > 0 or parent.state_slot is not None:
                return parent
            node = parent

    def _drop_state(self, node: HybridRadixTreeNode) -> None:
        if node.state_slot is not None:
            self.state_pool.free_slot(node.state_slot)
            node.state_slot = None
            del self.state_lru[node]

    def _drop_swa(self, node: HybridRadixTreeNode) -> None:
        if node.has_swa:
            assert node.swa_ref_count == 0
            self.allocator.free_swa(node.value)
            node.has_swa = False
            del self.swa_lru[node]
            self.swa_evictable_size -= node.length
