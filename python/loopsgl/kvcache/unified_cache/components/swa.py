# Adapted from SGLang v1.0.1:
# python/sglang/srt/mem_cache/unified_cache/components/swa.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: a window lock is identified by the position where it starts, which a node split
# does not change, where SGLang stamps the boundary node with a uuid. The value of a node is its
# full-attention rows, which the allocator maps to their window rows.

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List

import torch

from .base import ComponentType, EvictLayer, TreeComponent

if TYPE_CHECKING:
    from loopsgl.kvcache.allocator import SWATokenToKVPoolAllocator
    from loopsgl.kvcache.unified_radix_cache import UnifiedRadixCache, UnifiedTreeNode


class SWAComponent(TreeComponent):
    """Sliding-window KV, which a prefix needs only for the window before its end."""

    component_type = ComponentType.SWA

    def __init__(
        self,
        cache: UnifiedRadixCache,
        allocator: SWATokenToKVPoolAllocator,
        sliding_window_size: int,
    ) -> None:
        super().__init__(cache)
        self.allocator = allocator
        self.sliding_window_size = sliding_window_size

    def create_match_validator(self, target: EvictLayer) -> Callable[[UnifiedTreeNode], bool]:
        # Tokens with window KV that end at the current node; a window up to the root is complete.
        window_len = float("inf")

        def validator(node: UnifiedTreeNode) -> bool:
            nonlocal window_len
            has_data = self.node_has_component_data(node, target)
            window_len = window_len + node.length if has_data else 0
            return window_len >= self.sliding_window_size

        return validator

    def redistribute_on_node_split(self, parent: UnifiedTreeNode, child: UnifiedTreeNode) -> None:
        head, tail = self.data(parent), self.data(child)
        head.lock_ref = tail.lock_ref
        if tail.value is not None:
            head.value, tail.value = tail.value[: parent.length], tail.value[parent.length :]
            self.lru[parent] = None
        if tail.host_value is not None:
            head.host_value, tail.host_value = tail.host_value.split(parent.length)
            if tail.value is None:
                self.host_lru[parent] = None

    def free_device_value(self, value: torch.Tensor) -> None:
        self.allocator.free_swa(value)

    def device_indices(self, value: torch.Tensor) -> torch.Tensor:
        return self.allocator.translate_loc_from_full_to_swa(value.to(torch.int64))

    def nodes_of_prefix(self, node: UnifiedTreeNode) -> List[UnifiedTreeNode]:
        nodes, covered = [], 0
        while not node.is_root() and covered < self.sliding_window_size:
            nodes.append(node)
            covered += node.length
            node = node.parent
        return nodes

    def merge_incoming(
        self, node: UnifiedTreeNode, end: int, indices: torch.Tensor, live_start: int
    ) -> None:
        """Move the window rows of duplicate tokens from live_start on into nodes that lost
        theirs, or free them."""
        while end > live_start:
            start = end - node.length
            segment_start = max(start, live_start)
            incoming = indices[segment_start:end]
            if self.node_has_component_data(node):
                self.allocator.free_swa_segment(incoming, start_pos=segment_start)
            else:
                if segment_start > start:
                    self.cache.split_node(node, segment_start - start)
                value = self.cache.full.data(node).value
                self.allocator.move_swa(incoming, value)
                self.set_device_value(node, value)
            node, end = node.parent, segment_start
