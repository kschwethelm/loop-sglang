# Adapted from SGLang main (833eee79): python/sglang/srt/mem_cache/allocator/token.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: need_sort and its release list, and the CPU copy forwarding.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .base import BaseTokenToKVPoolAllocator

if TYPE_CHECKING:
    from loopsgl.kvcache.base import BaseKVCachePool


class TokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """An allocator managing the indices to kv cache data."""

    def __init__(
        self,
        size: int,
        dtype: torch.dtype,
        device: torch.device,
        kvcache: BaseKVCachePool | None,
    ) -> None:
        super().__init__(size, 1, dtype, device, kvcache)
        self.clear()

    def clear(self) -> None:
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(1, self.size + 1, dtype=torch.int32, device=self.device)
        self.free_group = None

    def available_size(self) -> int:
        # To avoid minor "len(free_pages) * 1" overhead
        return len(self.free_pages)

    def alloc(self, need_size: int) -> torch.Tensor | None:
        if need_size > len(self.free_pages):
            return None

        select_index = self.free_pages[:need_size]
        self.free_pages = self.free_pages[need_size:]
        return select_index

    def free(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return

        if self.free_group is None:
            self.free_pages = torch.cat((self.free_pages, free_index.to(torch.int32)))
        else:
            self.free_group.append(free_index)

    def free_page_ids(self, page_ids: torch.Tensor) -> None:
        # page_size == 1: page ids are token ids.
        self.free(page_ids)
