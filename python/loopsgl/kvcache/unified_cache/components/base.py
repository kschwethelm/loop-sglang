# Adapted from SGLang v1.0.1:
# python/sglang/srt/mem_cache/unified_cache/components/base.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: sessions, storage, external linkers and buffer mode.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import TYPE_CHECKING, Any, Callable, List

import torch

from loopsgl.kvcache.base import SizeInfo

if TYPE_CHECKING:
    from loopsgl.kvcache.hicache_controller import HostPool, HostRows, PoolTransfer
    from loopsgl.kvcache.unified_radix_cache import UnifiedRadixCache, UnifiedTreeNode


class ComponentType(IntEnum):
    FULL = 0
    SWA = 1
    MAMBA = 2


class EvictLayer(IntFlag):
    DEVICE = 1
    HOST = 2
    ALL = 3


@dataclass
class ComponentData:
    """What one component keeps on a node. A value of None means that it is not on the device."""

    value: Any = None
    host_value: HostRows | None = None
    lock_ref: int = 0


class TreeComponent(ABC):
    """One type of cache state in the tree: which rows a node holds, its locks and its LRU order."""

    component_type: ComponentType
    # Whether eviction follows the LRU lists of this component.
    uses_lru = True

    def __init__(self, cache: UnifiedRadixCache) -> None:
        self.cache = cache
        self.host_pool: HostPool | None = None
        self.evictable_size = 0
        self.protected_size = 0
        # Nodes with a device value, and nodes with only a host value, least recently used first.
        self.lru: OrderedDict[UnifiedTreeNode, None] = OrderedDict()
        self.host_lru: OrderedDict[UnifiedTreeNode, None] = OrderedDict()

    def data(self, node: UnifiedTreeNode) -> ComponentData:
        return node.component_data[self.component_type]

    @property
    def size_info(self) -> SizeInfo:
        return SizeInfo(self.evictable_size, self.protected_size)

    def node_has_component_data(
        self, node: UnifiedTreeNode, target: EvictLayer = EvictLayer.DEVICE
    ) -> bool:
        data = self.data(node)
        return (EvictLayer.DEVICE in target and data.value is not None) or (
            EvictLayer.HOST in target and data.host_value is not None
        )

    def value_len(self, node: UnifiedTreeNode) -> int:
        """The rows of this component that a node holds when it holds any."""
        return node.length

    # ======================= Values, sizes and LRU order ========================
    def set_device_value(self, node: UnifiedTreeNode, value: Any) -> None:
        data = self.data(node)
        assert data.value is None
        data.value = value
        if self.uses_lru:
            self.lru[node] = None
            self.host_lru.pop(node, None)
        if data.lock_ref > 0:
            self.protected_size += self.value_len(node)
        else:
            self.evictable_size += self.value_len(node)

    def clear_device_value(self, node: UnifiedTreeNode) -> Any:
        data = self.data(node)
        assert data.value is not None and data.lock_ref == 0
        value, data.value = data.value, None
        if self.uses_lru:
            del self.lru[node]
            if data.host_value is not None:
                self.host_lru[node] = None
        self.evictable_size -= self.value_len(node)
        return value

    def refresh_lru(self, node: UnifiedTreeNode) -> None:
        for lru in (self.lru, self.host_lru):
            if node in lru:
                lru.move_to_end(node)

    def change_lock(self, node: UnifiedTreeNode, unlock: bool) -> None:
        """Count a lock, also on a node without a value, which another request can fill."""
        data = self.data(node)
        was_locked = data.lock_ref > 0
        data.lock_ref += -1 if unlock else 1
        assert data.lock_ref >= 0
        if data.value is not None and was_locked != (data.lock_ref > 0):
            size = self.value_len(node) if unlock else -self.value_len(node)
            self.evictable_size += size
            self.protected_size -= size

    # ======================= Hooks of the tree ========================
    @abstractmethod
    def create_match_validator(self, target: EvictLayer) -> Callable[[UnifiedTreeNode], bool]:
        """Return a predicate for one walk from the root: whether a prefix may end at a node."""

    @abstractmethod
    def redistribute_on_node_split(self, parent: UnifiedTreeNode, child: UnifiedTreeNode) -> None:
        """Move the data of the first tokens of child to parent, its new parent."""

    @abstractmethod
    def free_device_value(self, value: Any) -> None:
        """Return the rows of a cleared value to their pool."""

    def evict_component(self, node: UnifiedTreeNode, target: EvictLayer) -> None:
        """Free what this component holds of a node on the device, the host, or both."""
        data = self.data(node)
        if EvictLayer.DEVICE in target and data.value is not None:
            self.free_device_value(self.clear_device_value(node))
        if EvictLayer.HOST in target and data.host_value is not None:
            assert self.host_pool is not None
            self.host_pool.free(data.host_value)
            data.host_value = None
            self.host_lru.pop(node, None)

    # ======================= Host copies ========================
    @abstractmethod
    def device_indices(self, value: Any) -> torch.Tensor:
        """The rows of a device value in the device pool of this component."""

    def nodes_of_prefix(self, node: UnifiedTreeNode) -> List[UnifiedTreeNode]:
        """The nodes, last first, whose data a request needs to resume at the end of node."""
        return [node]

    def build_backup(self, node: UnifiedTreeNode) -> PoolTransfer | None:
        """Give a node host rows, and return the copy that fills them, or None without room."""
        from loopsgl.kvcache.hicache_controller import PoolTransfer

        assert self.host_pool is not None
        data = self.data(node)
        assert data.value is not None and data.host_value is None
        size = self.value_len(node)
        if self.host_pool.available_size < size:
            self.cache.evict_host(self.component_type, size - self.host_pool.available_size)
        data.host_value = self.host_pool.alloc(size)
        if data.host_value is None:
            return None
        return PoolTransfer(self.host_pool, self.device_indices(data.value), data.host_value)
