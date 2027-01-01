# Adapted from SGLang main (833eee79): python/sglang/srt/mem_cache/allocator/base.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: prefill budgets, preallocation and load-back demands, id spaces, request
# sub-pools, recurrent state slots, reuse guards, PD transfer helpers, resizing and need_sort.
# Indices are int32, the dtype of loopsgl's page table, and every free takes whole pages.

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from loopsgl.kvcache.base import BaseKVCachePool


class BaseTokenToKVPoolAllocator(abc.ABC):
    """Hand out KV cache token locations; slot 0 and page 0 are reserved for padding."""

    @abc.abstractmethod
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kvcache: BaseKVCachePool | None,
    ) -> None:
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self._kvcache = kvcache

        self.free_pages = torch.empty((0,), dtype=torch.int32, device=device)
        # None: free right away. A list: hold frees until free_group_end().
        self.free_group: list[torch.Tensor] | None = None

    @property
    def size_full(self) -> int:
        return self.size

    @property
    def has_window_pool(self) -> bool:
        """Whether a sliding-window pool sits beside the full-attention one."""
        return False

    def available_size(self) -> int:
        return len(self.free_pages) * self.page_size

    def owner_available_size(self) -> int:
        """What the token pool can serve now: its full-attention side."""
        return self.available_size()

    def get_kvcache(self) -> BaseKVCachePool | None:
        return self._kvcache

    def free_group_begin(self) -> None:
        assert self.free_group is None, "Free groups do not nest."
        self.free_group = []

    def free_group_end(self) -> None:
        free_group, self.free_group = self.free_group, None
        assert free_group is not None
        if free_group:
            self.free(torch.cat(free_group))

    def debug_print(self) -> str:
        return f"#available-size: {self.available_size()}, "

    @abc.abstractmethod
    def clear(self) -> None: ...

    @abc.abstractmethod
    def alloc(self, need_size: int) -> torch.Tensor | None: ...

    @abc.abstractmethod
    def free(self, free_index: torch.Tensor) -> None: ...

    def free_full(self, free_index: torch.Tensor) -> None:
        """Release token locations that own no sliding-window peer."""
        self.free(free_index)
