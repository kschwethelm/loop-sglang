# Adapted from SGLang v1.0.1: python/sglang/srt/mem_cache/unified_radix_cache.py and
# mem_cache/unified_cache/unified_tree_core.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: the tree and the cache are one class, which calls its components directly instead
# of emitting deferred actions. Evicted full-attention rows are returned to the cache manager,
# which frees them and allocates the rows of a load. Copies need no acknowledgment, see
# hicache_controller.py.
# Removed features: sessions, storage, external linkers, buffer mode and other eviction policies.

from __future__ import annotations

import itertools
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Tuple, TypeAlias

import torch

from loopsgl.core import get_global_ctx
from loopsgl.utils import align_down

from .allocator import SWATokenToKVPoolAllocator
from .base import BaseCacheHandle, BasePrefixCache, InsertResult, MatchResult, SizeInfo
from .hicache_controller import DevicePool, HiCacheController, HostPool, PoolTransfer
from .sconv_pool import RecurrentStatePool
from .unified_cache.components import (
    ComponentData,
    ComponentType,
    EvictLayer,
    FullComponent,
    MambaComponent,
    SWAComponent,
    TreeComponent,
)

KEY_FN: TypeAlias = Callable[[torch.Tensor], Any]

# As SGLang's load_back_threshold: a shorter gain does not justify a load.
LOAD_BACK_THRESHOLD = 10
# As SGLang's time counter: tensor-parallel ranks must see the same order, which clocks do not ensure.
ACCESS_COUNTER = itertools.count(1)


class UnifiedTreeNode:
    counter: int = 0

    def __init__(self, key_fn: KEY_FN, tic: int | None = None, extra_key: Any = None) -> None:
        self.key_fn = key_fn
        # As SGLang's RadixKey.extra_key: separates prefixes with the same tokens.
        self.extra_key = extra_key
        self.children: Dict[Any, UnifiedTreeNode] = {}
        self._parent: UnifiedTreeNode | None = None
        self.id = UnifiedTreeNode.counter
        UnifiedTreeNode.counter += 1
        self.last_access_time = tic or next(ACCESS_COUNTER)
        self.component_data = [ComponentData() for _ in ComponentType]
        # The children that have full-attention KV on the device.
        self.num_device_children = 0
        self.hit_count = 0
        # Keeps the host values of a node during a load.
        self.host_lock_ref = 0
        # The latest host copy that reads device rows of this node.
        self.backup_event: torch.cuda.Event | None = None
        self.key: torch.Tensor

    def set_parent(self, parent: UnifiedTreeNode) -> None:
        self._parent = parent
        parent.children[self.child_key] = self

    @property
    def child_key(self) -> Tuple[Any, Any]:
        """The key of this node among the children of its parent."""
        return self.extra_key, self.key_fn(self.key)

    @property
    def length(self) -> int:
        return len(self.key)

    @property
    def parent(self) -> UnifiedTreeNode:
        assert self._parent is not None
        return self._parent

    def is_root(self) -> bool:
        return self._parent is None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def get_match_len(self, input_ids: torch.Tensor) -> int:
        from loopsgl.kernel import fast_compare_key

        # compare key and input_ids, find the first diff
        return fast_compare_key(self.key, input_ids)


@dataclass(frozen=True)
class UnifiedCacheHandle(BaseCacheHandle):
    """A prefix whose lock covers its full KV, and its window KV from swa_lock_start on."""

    node: UnifiedTreeNode
    swa_lock_start: int = 0
    # Prompt tokens whose full KV is cached, beyond the reusable prefix as well.
    full_hit_len: int = 0

    def get_matched_indices(self) -> torch.Tensor:
        node = self.node
        values: List[torch.Tensor] = []
        while not node.is_root():
            values.append(node.component_data[ComponentType.FULL].value)
            node = node.parent
        values.reverse()
        return torch.cat(values)


@dataclass(frozen=True)
class LoadBack:
    """The nodes of a prefix that lack device values, first tokens first, by component."""

    handle: UnifiedCacheHandle
    full_nodes: List[UnifiedTreeNode]
    swa_nodes: List[UnifiedTreeNode]
    needs_state: bool

    @property
    def num_full_tokens(self) -> int:
        return sum(node.length for node in self.full_nodes)

    @property
    def num_swa_tokens(self) -> int:
        return sum(node.length for node in self.swa_nodes)


class UnifiedRadixCache(BasePrefixCache):
    """Prefix cache with one tree for all types of cache state.

    Every node holds full-attention KV. For models with recurrent states, a prefix is reusable
    where a node holds them and, with sliding-window layers, where the window behind it still has
    its KV. Nodes lose their window KV and states before their full KV: an internal node then
    stays as a tombstone that a later insertion can refill.

    With a host cache, nodes also keep copies in CPU memory. A node that loses its device values
    then stays in the tree, and a later request loads them back.
    """

    def __init__(
        self,
        device: torch.device,
        swa_allocator: SWATokenToKVPoolAllocator | None = None,
        state_pool: RecurrentStatePool | None = None,
        sliding_window_size: int = 0,
    ) -> None:
        super().__init__()
        from loopsgl.kernel.radix import load_radix_module

        # Compiled on first use, which would block the first request that shares a prefix.
        load_radix_module()
        self.device = device
        self.page_size = get_global_ctx().page_size
        self.key_fn = _get_key_fn(self.page_size)
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)
        self.full = FullComponent(self)
        self.swa = SWAComponent(self, swa_allocator, sliding_window_size) if swa_allocator else None
        self.mamba = MambaComponent(self, state_pool) if state_pool is not None else None
        # In the order of a split: the values of the other components follow the full KV.
        self.components: List[TreeComponent] = [
            component for component in (self.full, self.swa, self.mamba) if component is not None
        ]
        self.root_node = UnifiedTreeNode(self.key_fn)
        self.controller: HiCacheController | None = None
        self.write_policy = "write_through"

    def init_hicache(
        self,
        controller: HiCacheController,
        device_pools: Dict[ComponentType, DevicePool],
        ratio: float,
        write_policy: str,
    ) -> None:
        """Add a host cache with ratio times the rows of every device pool."""
        assert self.root_node.is_leaf(), "Add the host cache before the first request."
        for component in self.components:
            pool = device_pools[component.component_type]
            num_rows = int(pool.num_host_rows * ratio)
            if component is not self.mamba:
                num_rows = align_down(num_rows, self.page_size)
            component.host_pool = HostPool(pool, num_rows, pin_memory=self.device.type == "cuda")
        self.controller = controller
        self.write_policy = write_policy

    @property
    def size_info(self) -> SizeInfo:
        return self.full.size_info

    # ======================= Matching and locking ========================
    def match_prefix(self, input_ids: torch.Tensor, extra_key: Any = None) -> MatchResult:
        """Return the longest prefix that a request can resume from on the device, and the longest
        one including host copies, if that is longer."""
        node, matched_len, full_hit_len = self.root_node, 0, 0
        targets = [EvictLayer.DEVICE] + ([EvictLayer.ALL] if self.controller else [])
        validators = [[c.create_match_validator(t) for c in self.components] for t in targets]
        best = [(node, 0)] * len(targets)
        tic = next(ACCESS_COUNTER)
        while matched_len < len(input_ids):
            child = node.children.get((extra_key, self.key_fn(input_ids[matched_len:])))
            if child is None:
                break
            node = child
            match_len = align_down(node.get_match_len(input_ids[matched_len:]), self.page_size)
            full_hit_len = matched_len + match_len
            if match_len != node.length:
                if self.mamba is not None:
                    node.last_access_time = tic
                    break  # Only the end of a node can hold the states to resume from.
                node = self.split_node(node, match_len)
            node.last_access_time = tic
            matched_len = full_hit_len
            for index, layer_validators in enumerate(validators):
                # Every validator must see every node.
                results = [validator(node) for validator in layer_validators]
                if all(results):
                    best[index] = (node, matched_len)
        handles = [
            replace(self._make_handle(best_node, best_len), full_hit_len=full_hit_len)
            for best_node, best_len in best
        ]
        self._touch(handles[-1].node)
        host_handle = None
        if handles[-1].cached_len - handles[0].cached_len >= LOAD_BACK_THRESHOLD:
            host_handle = handles[-1]
        return MatchResult(handles[0], host_handle)

    def _make_handle(self, node: UnifiedTreeNode, cached_len: int) -> UnifiedCacheHandle:
        window = self.swa.sliding_window_size if self.swa is not None else 0
        lock_start = max(0, align_down(cached_len - window, self.page_size))
        return UnifiedCacheHandle(cached_len, node, swa_lock_start=lock_start)

    def _touch(self, node: UnifiedTreeNode) -> None:
        """Mark what a request that resumes at this node uses as most recently used."""
        for component in self.components[1:]:
            for used_node in reversed(component.nodes_of_prefix(node)):
                component.refresh_lru(used_node)

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        assert isinstance(handle, UnifiedCacheHandle)
        node = handle.node
        while not node.is_root():
            self.full.change_lock(node, unlock)
            self.full.update_evictable_leaf_sets(node)
            node = node.parent
        if self.swa is not None:
            self._lock_window(handle, handle.cached_len, unlock)

    def _lock_window(self, handle: UnifiedCacheHandle, stop: int, unlock: bool) -> None:
        """Lock or unlock the window KV of a prefix from its lock start up to stop.

        Nodes are split at both ends, so that a lock never holds more than the window.
        """
        assert self.swa is not None
        start = handle.swa_lock_start
        node, end = handle.node, handle.cached_len
        while end > start:
            node_start = end - node.length
            if node_start >= stop:
                node, end = node.parent, node_start
                continue
            if end > stop:
                node, end = self.split_node(node, stop - node_start), stop
            if node_start < start:
                self.split_node(node, start - node_start)
            self.swa.change_lock(node, unlock)
            end -= node.length
            node = node.parent
        assert end == start

    def release_window(self, handle: UnifiedCacheHandle, start: int) -> UnifiedCacheHandle:
        """Unlock the window KV below start, which the request no longer reads."""
        self._lock_window(handle, start, unlock=True)
        return replace(handle, swa_lock_start=start)

    def lock_state(self, handle: UnifiedCacheHandle, unlock: bool = False) -> None:
        """Keep the states at the end of a prefix until the request has launched their copy."""
        if self.mamba is not None and handle.cached_len > 0:
            self.mamba.change_lock(handle.node, unlock)

    # ======================= Insertion ========================
    def insert_prefix(
        self,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
        extra_key: Any = None,
        *,
        protected_len: int = 0,
        swa_evicted_seqlen: int = 0,
        state_slot: int | None = None,
    ) -> InsertResult:
        """Insert a prefix and take over the rows of its new tokens.

        The caller frees the full-attention rows of the tokens before the returned cached_len,
        which the device held before.
        With recurrent states, the prefix ends at a checkpoint, whose slot the cache takes over.
        The tree already owns the rows below protected_len. Rows below swa_evicted_seqlen have
        no window KV. That of duplicate tokens moves into a tombstone or is freed here.
        """
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids, indices = input_ids[:insert_len], indices[:insert_len]
        assert protected_len % self.page_size == 0 and swa_evicted_seqlen % self.page_size == 0
        if self.swa is None:
            swa_evicted_seqlen = insert_len
        node, prefix_len = self._tree_walk(input_ids, extra_key)
        assert prefix_len >= protected_len
        device_node, device_len = node, prefix_len
        while not device_node.is_root() and self.full.data(device_node).value is None:
            device_len -= device_node.length
            device_node = device_node.parent
        if self.swa is not None:
            self.swa.merge_incoming(
                device_node, device_len, indices, max(protected_len, swa_evicted_seqlen)
            )
        self._refill_evicted(node, prefix_len, device_len, indices, swa_evicted_seqlen)

        # Cut the new tokens so that a lock of this prefix holds one window, page-aligned.
        window = self.swa.sliding_window_size if self.swa is not None else 0
        window = -(-window // self.page_size) * self.page_size
        live_start = min(max(prefix_len, swa_evicted_seqlen), insert_len)
        window_start = max(live_start, insert_len - window)
        start = prefix_len
        for end in (live_start, window_start, insert_len):
            if end == start:
                continue
            new_node = UnifiedTreeNode(self.key_fn, extra_key=extra_key)
            new_node.key = input_ids[start:end]
            new_node.hit_count = 1
            new_node.set_parent(node)
            self._set_device_rows(new_node, indices[start:end].clone(), start >= live_start)
            node, start = new_node, end

        if self.mamba is not None:
            assert state_slot is not None
            if self.mamba.node_has_component_data(node):
                self.mamba.free_device_value(state_slot)
            else:
                self.mamba.set_device_value(node, state_slot)
        self._touch(node)
        if self.controller is not None and self.write_policy != "write_back":
            self._backup_prefix(node)
        return InsertResult(device_len, self._make_handle(node, insert_len))

    def _set_device_rows(self, node: UnifiedTreeNode, rows: torch.Tensor, has_swa: bool) -> None:
        self.full.set_device_value(node, rows)
        if self.swa is not None and has_swa:
            self.swa.set_device_value(node, rows)
        self.full.update_evictable_leaf_sets(node)
        self.full.update_evictable_leaf_sets(node.parent)

    def _refill_evicted(
        self,
        node: UnifiedTreeNode,
        end: int,
        device_len: int,
        indices: torch.Tensor,
        live_start: int,
    ) -> None:
        """Give the rows of recomputed tokens to nodes that only the host held."""
        segments = []
        while end > device_len:
            start = end - node.length
            if start < live_start < end:
                self.split_node(node, live_start - start)
                start = live_start
            segments.append((node, start, end))
            node, end = node.parent, start
        for node, start, end in reversed(segments):
            self._set_device_rows(node, indices[start:end].clone(), start >= live_start)

    def split_node(self, node: UnifiedTreeNode, pos: int) -> UnifiedTreeNode:
        """Split a node, and return the new parent, which holds the first pos tokens."""
        assert 0 < pos < node.length
        parent = UnifiedTreeNode(self.key_fn, node.last_access_time, node.extra_key)
        parent.key = node.key[:pos]
        parent.set_parent(node.parent)
        parent.hit_count = node.hit_count
        parent.host_lock_ref = node.host_lock_ref
        parent.backup_event = node.backup_event
        node.key = node.key[pos:]
        node.set_parent(parent)
        for component in self.components:
            component.redistribute_on_node_split(parent, node)
        return parent

    def _tree_walk(
        self, input_ids: torch.Tensor, extra_key: Any = None
    ) -> Tuple[UnifiedTreeNode, int]:
        """Follow the cached tokens of a prefix, and split the node where they end."""
        prefix_len = 0
        node = self.root_node
        tic = next(ACCESS_COUNTER)
        while prefix_len < len(input_ids):
            child = node.children.get((extra_key, self.key_fn(input_ids[prefix_len:])))
            if child is None:
                break
            node = child
            # NOTE: at least 1 page is matched, so match_len >= page_size
            match_len = align_down(node.get_match_len(input_ids[prefix_len:]), self.page_size)
            prefix_len += match_len
            is_split = match_len != node.length
            if is_split:
                node = self.split_node(node, match_len)
            node.last_access_time = tic
            if is_split:
                break
        return node, prefix_len

    # ======================= Eviction from the device ========================
    def evict(self, size: int) -> torch.Tensor:
        """Evict least recently used leaves, and return their full KV for the caller to free."""
        if size == 0:
            return self.empty_tensor
        assert size <= self.full.evictable_size, (
            f"Cannot evict {size}, only {self.full.evictable_size} is evictable"
        )
        target = self.full.evictable_size - size
        while self.full.evictable_size > target:
            self._evict_device_leaf(self.full.evictable_device_leaves.least_recent())
        return self._take_freed()

    def evict_swa(self, size: int) -> torch.Tensor:
        """Free SWA KV of least recently used windows, and return the full KV of evicted leaves."""
        assert self.swa is not None
        target = self.swa.evictable_size - size
        assert target >= 0, f"Cannot evict {size}, only {self.swa.evictable_size} is evictable"
        for node in list(self.swa.lru):
            if self.swa.evictable_size <= target:
                break
            data = self.swa.data(node)
            if data.value is not None and data.lock_ref == 0:
                self._evict_internal_or_leaf(node, self.swa)
        return self._take_freed()

    def evict_state(self) -> torch.Tensor | None:
        """Free the least recently used state, and return the full KV of evicted leaves."""
        assert self.mamba is not None
        node = next((n for n in self.mamba.lru if self.mamba.data(n).lock_ref == 0), None)
        if node is None:
            return None
        self._evict_internal_or_leaf(node, self.mamba)
        return self._take_freed()

    def _take_freed(self) -> torch.Tensor:
        freed, self.full.freed = self.full.freed, []
        return torch.cat(freed) if freed else self.empty_tensor

    def _evict_internal_or_leaf(self, node: UnifiedTreeNode, trigger: TreeComponent) -> None:
        """Evict an unused leaf as a whole. Any other node only loses the value of the trigger,
        and its states, which are useless without their window."""
        if node in self.full.evictable_device_leaves.nodes:
            self._evict_device_leaf(node)
            return
        if self.write_policy == "write_back":
            self._backup_prefix(node)
        self._wait_backup(node)
        trigger.evict_component(node, EvictLayer.DEVICE)
        if self.mamba is not None and self.mamba.data(node).lock_ref == 0:
            self.mamba.evict_component(node, EvictLayer.DEVICE)

    def _evict_device_leaf(self, node: UnifiedTreeNode) -> None:
        """Take a leaf off the device, and out of the tree unless the host keeps it."""
        if self.write_policy == "write_back":
            self._backup_prefix(node)
        self._wait_backup(node)
        for component in reversed(self.components):
            component.evict_component(node, EvictLayer.DEVICE)
        self.full.update_evictable_leaf_sets(node)
        self.full.update_evictable_leaf_sets(node.parent)
        if not self.full.node_has_component_data(node, EvictLayer.HOST):
            self._remove_leaf(node)

    def _remove_leaf(self, node: UnifiedTreeNode, *, prune_device: bool = True) -> None:
        """Remove a leaf from the tree, and then its ancestors while they are leaves without a
        state, which no request can resume from.

        Without prune_device, ancestors with rows on the device stay until an eviction there.
        """
        while True:
            assert node.is_leaf() and node.host_lock_ref == 0
            self._wait_backup(node)
            for component in reversed(self.components):
                component.evict_component(node, EvictLayer.ALL)
            parent = node.parent
            del parent.children[node.child_key]
            self.full.evictable_device_leaves.update(node, False)
            self.full.evictable_host_leaves.update(node, False)
            self.full.update_evictable_leaf_sets(parent)
            if (
                self.mamba is None
                or parent.is_root()
                or not parent.is_leaf()
                or self.full.data(parent).lock_ref > 0
                or parent.host_lock_ref > 0
                or (not prune_device and self.full.data(parent).value is not None)
                or self.mamba.node_has_component_data(parent, EvictLayer.ALL)
            ):
                return
            node = parent

    def _wait_backup(self, node: UnifiedTreeNode) -> None:
        if node.backup_event is not None:
            assert self.controller is not None
            self.controller.wait_backup(node.backup_event)
            node.backup_event = None

    # ======================= Host cache ========================
    def record_hit(self, handle: UnifiedCacheHandle) -> None:
        """Count that a request resumes from a prefix, which selective backups wait for."""
        if self.controller is None:
            return
        for node in self.full.nodes_of_prefix(handle.node):
            node.hit_count += 1
        if self.write_policy == "write_through_selective":
            self._backup_prefix(handle.node)

    def _backup_prefix(self, node: UnifiedTreeNode) -> None:
        """Copy to the host what a request needs to resume at the end of node, and what the host
        lacks. A node keeps full KV on the host only if its parent does."""
        if self.controller is None:
            return
        min_hits = 2 if self.write_policy == "write_through_selective" else 1
        transfers: List[PoolTransfer] = []
        copied: List[UnifiedTreeNode] = []
        path = [n for n in self.full.nodes_of_prefix(node) if self.full.data(n).host_value is None]
        # An eviction from the host must not remove the ancestors of the new copies.
        with self._host_locked(node):
            for component in self.components:
                nodes = path if component is self.full else component.nodes_of_prefix(node)
                for n in reversed(nodes):
                    data = component.data(n)
                    if data.host_value is not None:
                        continue
                    has_parent = component is self.full or self.full.data(n).host_value is not None
                    if data.value is None or n.hit_count < min_hits or not has_parent:
                        if component is self.full:
                            break
                        continue
                    transfer = component.build_backup(n)
                    if transfer is None:
                        break
                    transfers.append(transfer)
                    copied.append(n)
        if transfers:
            event = self.controller.backup(transfers)
            for n in copied:
                n.backup_event = event

    @contextmanager
    def _host_locked(self, node: UnifiedTreeNode) -> Iterator[None]:
        """Keep the host values of a path. Its nodes may be split meanwhile."""
        self._change_host_lock(node, 1)
        try:
            yield
        finally:
            self._change_host_lock(node, -1)

    def _change_host_lock(self, node: UnifiedTreeNode, change: int) -> None:
        for n in self.full.nodes_of_prefix(node):
            n.host_lock_ref += change
            self.full.update_evictable_leaf_sets(n)

    def evict_host(self, component_type: ComponentType, size: int) -> None:
        """Free at least size rows of a host pool, if unused nodes hold them.

        Only nodes without a device value give up their copies.
        """
        component = next(c for c in self.components if c.component_type == component_type)
        assert component.host_pool is not None
        target = component.host_pool.available_size + size
        if component is self.full:
            leaves = self.full.evictable_host_leaves
            while component.host_pool.available_size < target and leaves.nodes:
                self._remove_leaf(leaves.least_recent(), prune_device=False)
            return
        for node in list(component.host_lru):
            if component.host_pool.available_size >= target:
                return
            if node not in component.host_lru or node.host_lock_ref > 0:
                continue
            if node in self.full.evictable_host_leaves.nodes:
                self._remove_leaf(node, prune_device=False)
                continue
            component.evict_component(node, EvictLayer.HOST)
            if self.mamba is not None:
                self.mamba.evict_component(node, EvictLayer.HOST)

    def prepare_load_back(self, handle: UnifiedCacheHandle) -> LoadBack:
        """Lock a prefix, and list what the device lacks of it. finish_load_back() must follow."""
        self._change_host_lock(handle.node, 1)
        self.lock_handle(handle)
        self.lock_state(handle)
        swa_nodes: List[UnifiedTreeNode] = []
        if self.swa is not None:
            swa_nodes = [
                node
                for node in self.swa.nodes_of_prefix(handle.node)
                if self.swa.data(node).value is None
            ]
        full_nodes = [
            node
            for node in self.full.nodes_of_prefix(handle.node)
            if self.full.data(node).value is None
        ]
        needs_state = self.mamba is not None and self.mamba.data(handle.node).value is None
        return LoadBack(handle, full_nodes[::-1], swa_nodes[::-1], needs_state)

    def finish_load_back(
        self,
        load: LoadBack,
        full_rows: torch.Tensor | None = None,
        swa_rows: torch.Tensor | None = None,
        state_slot: int | None = None,
    ) -> None:
        """Fill the allocated rows from the host and unlock the prefix, or only unlock it."""
        if full_rows is not None:
            transfers = self._commit_load_back(load, full_rows, swa_rows, state_slot)
            assert self.controller is not None
            self.controller.load(transfers)
        self.lock_state(load.handle, unlock=True)
        self.lock_handle(load.handle, unlock=True)
        self._change_host_lock(load.handle.node, -1)

    def _commit_load_back(
        self,
        load: LoadBack,
        full_rows: torch.Tensor,
        swa_rows: torch.Tensor | None,
        state_slot: int | None,
    ) -> List[PoolTransfer]:
        transfers: List[PoolTransfer] = []

        def add_transfer(component: TreeComponent, node: UnifiedTreeNode, value: Any) -> None:
            component.set_device_value(node, value)
            host_rows = component.data(node).host_value
            assert component.host_pool is not None and host_rows is not None
            rows = component.device_indices(value)
            transfers.append(PoolTransfer(component.host_pool, rows, host_rows))

        offset = 0
        for node in load.full_nodes:
            rows = full_rows[offset : offset + node.length].clone()
            add_transfer(self.full, node, rows)
            offset += node.length
        assert offset == len(full_rows)
        if load.swa_nodes:
            assert self.swa is not None and swa_rows is not None
            values = [self.full.data(node).value for node in load.swa_nodes]
            self.swa.allocator.set_full_to_swa_mapping(torch.cat(values), swa_rows)
            for node, value in zip(load.swa_nodes, values, strict=True):
                add_transfer(self.swa, node, value)
        if load.needs_state:
            assert self.mamba is not None and state_slot is not None
            add_transfer(self.mamba, load.handle.node, state_slot)
        self._touch(load.handle.node)
        return transfers

    # ======================= Maintenance ========================
    def _nodes(self) -> List[UnifiedTreeNode]:
        """All nodes, parents first."""
        nodes, stack = [], list(self.root_node.children.values())
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(node.children.values())
        return nodes

    def clear_host(self) -> None:
        """Drop all host copies, and the nodes that only the host held."""
        if self.controller is None:
            return
        for node in reversed(self._nodes()):
            if self.full.data(node).value is None:
                assert node.is_leaf() and node.host_lock_ref == 0
                for component in reversed(self.components):
                    component.evict_component(node, EvictLayer.ALL)
                del node.parent.children[node.child_key]
                self.full.evictable_host_leaves.update(node, False)
            else:
                for component in self.components:
                    component.evict_component(node, EvictLayer.HOST)
                self.full.update_evictable_leaf_sets(node)

    def reset(self) -> None:
        raise NotImplementedError("UnifiedRadixCache.reset is not implemented")

    def check_integrity(self) -> None:
        """Compare the counters, leaf sets and host pools with the tree."""
        nodes = self._nodes()
        for component in self.components:
            device = [n for n in nodes if component.data(n).value is not None]
            locked = sum(component.value_len(n) for n in device if component.data(n).lock_ref > 0)
            total = sum(component.value_len(n) for n in device)
            if component.size_info != SizeInfo(total - locked, locked):
                raise RuntimeError(f"{component.component_type.name} size accounting failed.")
            if component.uses_lru and set(component.lru) != set(device):
                raise RuntimeError(f"{component.component_type.name} LRU accounting failed.")
            if component.host_pool is not None:
                held = [component.data(n).host_value for n in nodes]
                used = sum(rows.size for rows in held if rows is not None)
                if component.host_pool.available_size + used != component.host_pool.num_rows:
                    raise RuntimeError(f"{component.component_type.name} host accounting failed.")
        for node in nodes:
            full = self.full.data(node)
            on_device, on_host = full.value is not None, full.host_value is not None
            parent = self.full.data(node.parent)
            if not (on_device or on_host) or (
                not node.parent.is_root()
                and (
                    on_device > (parent.value is not None)
                    or on_host > (parent.host_value is not None)
                )
            ):
                raise RuntimeError("A node holds KV that its parent lacks.")
            device_children = sum(
                self.full.data(c).value is not None for c in node.children.values()
            )
            is_device_leaf = on_device and full.lock_ref == 0 and device_children == 0
            is_host_leaf = not on_device and full.lock_ref == 0 and node.is_leaf()
            if (
                device_children != node.num_device_children
                or is_device_leaf != (node in self.full.evictable_device_leaves.nodes)
                or is_host_leaf != (node in self.full.evictable_host_leaves.nodes)
                or node.host_lock_ref != 0
            ):
                raise RuntimeError("Leaf accounting failed.")


def _get_key_fn(page_size: int) -> KEY_FN:
    if page_size == 1:
        return lambda x: x[0].item()
    return lambda x: tuple(x[:page_size].tolist())
