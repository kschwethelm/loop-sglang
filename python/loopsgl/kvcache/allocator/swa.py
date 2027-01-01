# Adapted from SGLang main (833eee79): python/sglang/srt/mem_cache/allocator/swa.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: per-request SWA rings, alloc_extend and alloc_decode (CacheManager allocates
# whole pages through alloc), fused decode writes, NPU paths, the get_and_clear_swa_pages kernel,
# prefill budgets, preallocation demands, id spaces, PD transfer helpers, resizing, the
# invariant registry, and PureSWATokenToKVPoolAllocator.
# Every free takes page-aligned segments of whole pages whose SWA peers are all mapped or all
# released, so free() and free_swa() take the segment path, which never synchronizes the host.
# alloc_swa_tail() is the whole-page counterpart of alloc_extend_swa_tail().

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from .base import BaseTokenToKVPoolAllocator
from .paged import PagedTokenToKVPoolAllocator
from .token import TokenToKVPoolAllocator

if TYPE_CHECKING:
    from loopsgl.kvcache.swa_memory_pool import SWAKVPool


class SWATokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Allocator for SWA hybrid KV cache."""

    @property
    def has_window_pool(self) -> bool:
        return True

    def __init__(
        self,
        size: int,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kvcache: SWAKVPool,
    ) -> None:
        self._size_full = size
        self._size_swa = size_swa
        self.dtype = dtype
        self.device = device
        self.page_size = page_size
        self.free_group: list[torch.Tensor] | None = None

        self.full_attn_allocator: TokenToKVPoolAllocator | PagedTokenToKVPoolAllocator
        self.swa_attn_allocator: TokenToKVPoolAllocator | PagedTokenToKVPoolAllocator
        if page_size == 1:
            self.full_attn_allocator = TokenToKVPoolAllocator(
                size, dtype, device, kvcache.full_kv_pool
            )
            self.swa_attn_allocator = TokenToKVPoolAllocator(
                size_swa, dtype, device, kvcache.swa_kv_pool
            )
        else:
            self.full_attn_allocator = PagedTokenToKVPoolAllocator(
                size, page_size, dtype, device, kvcache.full_kv_pool
            )
            self.swa_attn_allocator = PagedTokenToKVPoolAllocator(
                size_swa, page_size, dtype, device, kvcache.swa_kv_pool
            )
        # Trailing -1: a last_loc of -1 (no prefix) indexes it, so alloc_extend and
        # alloc_decode see -1 on the SWA side as well.
        self.full_to_swa_index_mapping = torch.cat(
            [
                torch.zeros(size + self.page_size, dtype=torch.int64, device=device),
                torch.tensor([-1], dtype=torch.int64, device=device),
            ]
        )
        self._page_offsets = torch.arange(page_size, dtype=torch.int64, device=device)
        self.swa_page_ids_group: list[torch.Tensor] = []

        self._kvcache = kvcache
        self.clear()
        kvcache.register_mapping(self.full_to_swa_index_mapping)

    def available_size(self) -> int:
        return min(
            self.full_attn_allocator.available_size(),
            self.swa_attn_allocator.available_size(),
        )

    def owner_available_size(self) -> int:
        """What the token pool can serve now: its full-attention side."""
        return self.full_available_size()

    def full_available_size(self) -> int:
        return self.full_attn_allocator.available_size()

    def swa_available_size(self) -> int:
        return self.swa_attn_allocator.available_size()

    @property
    def size(self) -> int:  # type: ignore[override]
        return min(self._size_full, self._size_swa)

    @property
    def size_swa(self) -> int:
        return self._size_swa

    @property
    def size_full(self) -> int:
        return self._size_full

    def debug_print(self) -> str:
        msg = ""
        msg += f"#swa-available-size: {self.swa_available_size()}, "
        msg += f"#full-attn-available-size: {self.full_attn_allocator.available_size()}, "
        return msg

    def get_kvcache(self) -> SWAKVPool:
        return cast("SWAKVPool", self._kvcache)

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        return self.get_kvcache().translate_loc_from_full_to_swa(kv_indices)

    def alloc(self, need_size: int) -> torch.Tensor | None:
        if need_size > self.full_attn_allocator.available_size():
            return None
        if need_size > self.swa_attn_allocator.available_size():
            return None

        alloc_full_indices = self.full_attn_allocator.alloc(need_size)
        alloc_swa_indices = self.swa_attn_allocator.alloc(need_size)
        assert alloc_full_indices is not None
        assert alloc_swa_indices is not None

        self.set_full_to_swa_mapping(alloc_full_indices, alloc_swa_indices)
        return alloc_full_indices

    def alloc_swa_tail(self, need_size: int, swa_tail_len: int) -> torch.Tensor | None:
        """Allocate full KV for every token and SWA KV only for the last swa_tail_len."""
        assert 0 <= swa_tail_len <= need_size and swa_tail_len % self.page_size == 0
        if need_size > self.full_attn_allocator.available_size():
            return None
        if swa_tail_len > self.swa_attn_allocator.available_size():
            return None

        alloc_full_indices = self.full_attn_allocator.alloc(need_size)
        assert alloc_full_indices is not None
        if swa_tail_len == 0:
            return alloc_full_indices

        alloc_swa_indices = self.swa_attn_allocator.alloc(swa_tail_len)
        assert alloc_swa_indices is not None
        self.set_full_to_swa_mapping(alloc_full_indices[-swa_tail_len:], alloc_swa_indices)
        if swa_tail_len < need_size:
            self.clear_full_to_swa_mapping(alloc_full_indices[:-swa_tail_len])
        return alloc_full_indices

    def free(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return

        # NOTE: the API is not idempotent.
        # SWA first: it reads the mapping, and a cache action later in this group
        # can re-point free_index at a different SWA slot.
        self.free_swa(free_index)
        self.free_full(free_index)

    def set_full_to_swa_mapping(
        self, full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        if full_indices.numel() == 0:
            return
        assert full_indices.numel() == swa_indices.numel()
        full_indices = full_indices.to(torch.int64)
        swa_indices = swa_indices.to(self.full_to_swa_index_mapping.dtype)
        self.full_to_swa_index_mapping[full_indices] = swa_indices

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        if full_indices.numel() == 0:
            return
        full_indices = full_indices.to(torch.int64)
        # CUDA: index_fill_ passes the 0 as a kernel argument; mapping[idx] = 0
        # copies a host-resident scalar and blocks until the stream drains.
        self.full_to_swa_index_mapping.index_fill_(0, full_indices, 0)

    def move_swa(self, src_indices: torch.Tensor, dst_indices: torch.Tensor) -> None:
        """Give the SWA peers of whole pages to other full pages, which have none."""
        swa_indices = self.full_to_swa_index_mapping[src_indices.to(torch.int64)]
        self.clear_full_to_swa_mapping(src_indices)
        self.set_full_to_swa_mapping(dst_indices, swa_indices)

    def free_swa(self, free_index: torch.Tensor) -> None:
        """Release the SWA peers of whole pages and clear their mapping."""
        if free_index.numel() == 0:
            return
        self._free_swa_pages(free_index, start_pos=0)

    def free_swa_segment(self, free_index: torch.Tensor, *, start_pos: int) -> None:
        """free_swa() for a kv-row segment that starts on a page boundary."""
        if free_index.numel() == 0:
            return
        self._free_swa_pages(free_index, start_pos=start_pos)

    def _free_swa_pages(self, free_index: torch.Tensor, start_pos: int) -> None:
        ps = self.page_size
        assert start_pos % ps == 0, f"segment start {start_pos} is not page-aligned"
        assert free_index.numel() % ps == 0, "Free whole pages."
        full_page_representatives = free_index[::ps].to(torch.int64)
        swa_tokens = self.full_to_swa_index_mapping[full_page_representatives]
        if ps == 1:
            swa_pages = swa_tokens
            mapping_indices = full_page_representatives
        else:
            # Both pools page in step, so a rep's peer page is the whole peer page.
            swa_pages = swa_tokens // ps
            mapping_indices = self._expand_to_full_pages(full_page_representatives)
        self.clear_full_to_swa_mapping(mapping_indices)

        if self.free_group is not None:
            # Resolve ownership now. A cache action later in this group may
            # install a new mapping for the same full index.
            self.swa_page_ids_group.append(swa_pages)
            return

        self.swa_attn_allocator.free_page_ids(swa_pages)

    def free_full(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return
        self.full_attn_allocator.free(free_index)

    def free_group_begin(self) -> None:
        super().free_group_begin()
        self.swa_page_ids_group = []
        # No full-side pile here: the full allocator's own group defers those.
        self.full_attn_allocator.free_group_begin()

    def free_group_end(self) -> None:
        super().free_group_end()
        if self.swa_page_ids_group:
            swa_page_ids_group = self.swa_page_ids_group
            self.swa_page_ids_group = []
            self.swa_attn_allocator.free_page_ids(torch.cat(swa_page_ids_group))
        self.full_attn_allocator.free_group_end()

    def _expand_to_full_pages(self, indices: torch.Tensor) -> torch.Tensor:
        base = (indices // self.page_size) * self.page_size
        return (base[:, None] + self._page_offsets[None, :]).reshape(-1)

    def clear(self) -> None:
        self.swa_attn_allocator.clear()
        self.full_attn_allocator.clear()
        # Note: the last item is -1, we don't clear it, see the comment in __init__
        self.full_to_swa_index_mapping[:-1].fill_(0)
        self.free_group = None
        self.swa_page_ids_group = []
