# Adapted from SGLang v1.0.1:
# python/sglang/srt/mem_cache/unified_cache/components/full.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: the cache returns evicted rows to its caller, which owns the allocator.

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Any, Callable, List, Set, Tuple

import torch

from .base import ComponentType, EvictLayer, TreeComponent

if TYPE_CHECKING:
    from loopsgl.kvcache.unified_radix_cache import UnifiedRadixCache, UnifiedTreeNode


class LeafSet:
    """Evictable leaves, as in SGLang, and a heap that finds the least recently used one."""

    def __init__(self) -> None:
        self.nodes: Set[UnifiedTreeNode] = set()
        # Entries are (timestamp, id, node). They may be outdated, which popping checks.
        self._heap: List[Tuple[int, int, UnifiedTreeNode]] = []

    def update(self, node: UnifiedTreeNode, evictable: bool) -> None:
        if not evictable:
            self.nodes.discard(node)
        elif node not in self.nodes:
            self.nodes.add(node)
            if len(self._heap) > 2 * len(self.nodes) + 64:
                self._heap = [(n.last_access_time, n.id, n) for n in self.nodes]
                heapq.heapify(self._heap)
            else:
                heapq.heappush(self._heap, (node.last_access_time, node.id, node))

    def least_recent(self) -> UnifiedTreeNode:
        while True:
            assert self._heap, "No evictable leaf is left"
            timestamp, node_id, node = self._heap[0]
            if node not in self.nodes:
                heapq.heappop(self._heap)
            elif node.last_access_time != timestamp:
                # Timestamps only grow, so the entry sorts too early, never too late.
                heapq.heapreplace(self._heap, (node.last_access_time, node_id, node))
            else:
                return node


class FullComponent(TreeComponent):
    """Full-attention KV, which every token of a prefix needs.

    The device holds it for a part of the tree that contains the root, and so does the host. Only
    leaves of these parts are evicted.
    """

    component_type = ComponentType.FULL
    uses_lru = False

    def __init__(self, cache: UnifiedRadixCache) -> None:
        super().__init__(cache)
        self.evictable_device_leaves = LeafSet()
        self.evictable_host_leaves = LeafSet()
        self.freed: List[torch.Tensor] = []

    def set_device_value(self, node: UnifiedTreeNode, value: Any) -> None:
        super().set_device_value(node, value)
        node.parent.num_device_children += 1

    def clear_device_value(self, node: UnifiedTreeNode) -> Any:
        node.parent.num_device_children -= 1
        return super().clear_device_value(node)

    def update_evictable_leaf_sets(self, node: UnifiedTreeNode) -> None:
        if node.is_root():
            return
        data = self.data(node)
        unlocked = data.lock_ref == 0
        host_only = data.value is None and data.host_value is not None
        self.evictable_device_leaves.update(
            node, unlocked and data.value is not None and node.num_device_children == 0
        )
        self.evictable_host_leaves.update(
            node, unlocked and host_only and node.is_leaf() and node.host_lock_ref == 0
        )

    def create_match_validator(self, target: EvictLayer) -> Callable[[UnifiedTreeNode], bool]:
        return lambda node: self.node_has_component_data(node, target)

    def redistribute_on_node_split(self, parent: UnifiedTreeNode, child: UnifiedTreeNode) -> None:
        head, tail = self.data(parent), self.data(child)
        head.lock_ref = tail.lock_ref
        if tail.value is not None:
            head.value, tail.value = tail.value[: parent.length], tail.value[parent.length :]
            parent.num_device_children = 1
        if tail.host_value is not None:
            head.host_value, tail.host_value = tail.host_value.split(parent.length)

    def free_device_value(self, value: torch.Tensor) -> None:
        self.freed.append(value)

    def device_indices(self, value: torch.Tensor) -> torch.Tensor:
        return value

    def nodes_of_prefix(self, node: UnifiedTreeNode) -> List[UnifiedTreeNode]:
        nodes = []
        while not node.is_root():
            nodes.append(node)
            node = node.parent
        return nodes
