# Adapted from SGLang v1.0.1:
# python/sglang/srt/mem_cache/unified_cache/components/mamba.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: the value of a node is a slot of the state pool. A request copies the state when
# its first forward starts, so a lock lasts only from its admission to that forward.
# Removed features: caps on the states of a path, cost-based eviction, quantized checkpoints and
# checkpoints that exist only on the host.

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from .base import ComponentType, EvictLayer, TreeComponent

if TYPE_CHECKING:
    from loopsgl.kvcache.sconv_pool import RecurrentStatePool
    from loopsgl.kvcache.unified_radix_cache import UnifiedRadixCache, UnifiedTreeNode


class MambaComponent(TreeComponent):
    """Recurrent states after the last token of a node, where a request can resume."""

    component_type = ComponentType.MAMBA

    def __init__(self, cache: UnifiedRadixCache, state_pool: RecurrentStatePool) -> None:
        super().__init__(cache)
        self.state_pool = state_pool

    def value_len(self, node: UnifiedTreeNode) -> int:
        return 1

    def create_match_validator(self, target: EvictLayer) -> Callable[[UnifiedTreeNode], bool]:
        return lambda node: self.node_has_component_data(node, target)

    def redistribute_on_node_split(self, parent: UnifiedTreeNode, child: UnifiedTreeNode) -> None:
        """The state stays at the end of the child."""

    def free_device_value(self, value: int) -> None:
        self.state_pool.free_slot(value)

    def device_indices(self, value: int) -> torch.Tensor:
        slot = torch.tensor([value], pin_memory=self.state_pool.device.type == "cuda")
        return slot.to(self.state_pool.device, non_blocking=True)
