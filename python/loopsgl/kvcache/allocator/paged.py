# Adapted from SGLang main (833eee79): python/sglang/srt/mem_cache/allocator/paged.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: alloc_extend and alloc_decode with their kernels, because loopsgl's
# CacheManager allocates whole pages and writes the page table itself; staged pages, reuse
# guards, sorting and the debug mode.
# free() takes page-aligned segments of whole pages, as SGLang's free_segment() does, and reads
# one location per page instead of calling torch.unique, which would synchronize the host.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .base import BaseTokenToKVPoolAllocator

if TYPE_CHECKING:
    from loopsgl.kvcache.base import BaseKVCachePool


class PagedTokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Same interface as `TokenToKVPoolAllocator`, but the indices handed to one
    request are always page-aligned.
    """

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kvcache: BaseKVCachePool | None,
    ) -> None:
        super().__init__(size, page_size, dtype, device, kvcache)
        self.num_pages = size // page_size
        self._page_offsets = torch.arange(page_size, dtype=torch.int32, device=device)
        self.clear()

    def clear(self) -> None:
        # The padded page 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(1, self.num_pages + 1, dtype=torch.int32, device=self.device)
        self.free_group = None

    def alloc(self, need_size: int) -> torch.Tensor | None:
        # page-aligned allocation, returning contiguous indices of pages
        assert need_size % self.page_size == 0, "The allocation size should be page-aligned"
        num_pages = need_size // self.page_size
        if num_pages > len(self.free_pages):
            return None

        out_pages = self.free_pages[:num_pages]
        self.free_pages = self.free_pages[num_pages:]
        out_indices = (out_pages[:, None] * self.page_size + self._page_offsets).reshape(-1)
        return out_indices

    def free(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return
        assert free_index.numel() % self.page_size == 0, "Free whole pages."

        if self.free_group is None:
            self.free_page_ids(free_index[:: self.page_size] // self.page_size)
        else:
            self.free_group.append(free_index)

    def free_page_ids(self, page_ids: torch.Tensor) -> None:
        self.free_pages = torch.cat((self.free_pages, page_ids.to(torch.int32)))
