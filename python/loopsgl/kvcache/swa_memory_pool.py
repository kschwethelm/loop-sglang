# Adapted from SGLang main (833eee79): python/sglang/srt/mem_cache/swa_memory_pool.py and
# base_swa_memory_pool.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the MLA and DSA sub-pool classes, custom memory pools, the memory saver,
# post-capture backing, layer transfer counters, id spaces and KVLayerRouter, PD buffer infos and
# move_kv_cache.
# store_kv() receives the location of the sub-pool it writes: attention backends translate the
# write locations of sliding-window layers once per forward, as SGLang's backends do, and pass
# them in place of SGLang's bundled KVWriteLoc.
# The CPU copy is one byte tensor (full rows, SWA rows, the SWA row mask), because loopsgl's
# retraction stores a single tensor per request.

from __future__ import annotations

from typing import Dict, List, Tuple, Type

import torch

from .base import BaseKVCachePool
from .mha_pool import MHAKVCache, MHAKVCacheMXFP8


class SWAKVPool(BaseKVCachePool):
    """Hybrid full/SWA cache composed of two MHA pools.

    Requests and the page table hold full-pool locations only.
    full_to_swa_index_mapping translates them to SWA locations, with 0 meaning no SWA row.
    """

    def __init__(
        self,
        size: int,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        swa_attention_layer_ids: List[int],
        full_attention_layer_ids: List[int],
        device: torch.device,
        pool_class: Type[MHAKVCache] = MHAKVCache,
    ) -> None:
        assert size % page_size == 0 and size_swa % page_size == 0
        self.size = size
        self.size_swa = size_swa
        self.page_size = page_size
        self.head_num = head_num
        self.head_dim = head_dim
        self.swa_layer_nums = len(swa_attention_layer_ids)
        self.full_layer_nums = len(full_attention_layer_ids)
        self.layer_num = self.full_layer_nums + self.swa_layer_nums
        # Each sub-pool reserves its page 0 for padding, as the single pool does.
        self.full_kv_pool = pool_class(
            num_kv_heads=head_num,
            num_layers=self.full_layer_nums,
            head_dim=head_dim,
            num_pages=size // page_size + 1,
            page_size=page_size,
            dtype=dtype,
            device=device,
        )
        self.swa_kv_pool = pool_class(
            num_kv_heads=head_num,
            num_layers=self.swa_layer_nums,
            head_dim=head_dim,
            num_pages=size_swa // page_size + 1,
            page_size=page_size,
            dtype=dtype,
            device=device,
        )
        # {layer_id: (index, is_swa_layer)}
        self.layers_mapping: Dict[int, Tuple[int, bool]] = {}
        for full_attn_layer_id, global_layer_id in enumerate(full_attention_layer_ids):
            self.layers_mapping[global_layer_id] = (full_attn_layer_id, False)
        for swa_layer_id, global_layer_id in enumerate(swa_attention_layer_ids):
            self.layers_mapping[global_layer_id] = (swa_layer_id, True)
        assert sorted(self.layers_mapping) == list(range(self.layer_num))
        self.full_to_swa_index_mapping: torch.Tensor | None = None

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor) -> None:
        self.full_to_swa_index_mapping = full_to_swa_index_mapping

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        assert self.full_to_swa_index_mapping is not None
        # -1 in kv_indices maps to -1 via the sentinel appended to the mapping.
        return self.full_to_swa_index_mapping[kv_indices]

    def is_swa_layer(self, layer_id: int) -> bool:
        return self.layers_mapping[layer_id][1]

    def _sub_pool(self, layer_id: int) -> Tuple[MHAKVCache, int]:
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        return (self.swa_kv_pool if is_swa_layer else self.full_kv_pool), layer_id_pool

    def k_cache(self, index: int) -> torch.Tensor:
        pool, layer_id_pool = self._sub_pool(index)
        return pool.k_cache(layer_id_pool)

    def v_cache(self, index: int) -> torch.Tensor:
        pool, layer_id_pool = self._sub_pool(index)
        return pool.v_cache(layer_id_pool)

    def kv_scales(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pool, layer_id_pool = self._sub_pool(index)
        assert isinstance(pool, MHAKVCacheMXFP8)
        return pool.kv_scales(layer_id_pool)

    def dequantize(
        self,
        index: int,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        window_left: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # page_table already indexes the sub-pool of this layer, as out_loc does in store_kv.
        pool, layer_id_pool = self._sub_pool(index)
        assert isinstance(pool, MHAKVCacheMXFP8)
        return pool.dequantize(layer_id_pool, page_table, cache_seqlens, cu_seqlens_q, window_left)

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        # out_loc already indexes the sub-pool of this layer; the backend translated it.
        pool, layer_id_pool = self._sub_pool(layer_id)
        pool.store_kv(k, v, out_loc, layer_id_pool)

    def cpu_copy_size(self, num_tokens: int) -> int:
        """Bound the CPU copy, which holds SWA rows only for tokens that still own one."""
        return (
            self.full_kv_pool.cpu_copy_size(num_tokens)
            + num_tokens
            + self.swa_kv_pool.cpu_copy_size(num_tokens)
        )

    def get_cpu_copy(self, indices: torch.Tensor, swa_start: int = 0) -> torch.Tensor:
        # For SWA, we need to copy KV cache from both full and SWA pools
        # The indices are for the full pool, and we use mapping to get SWA indices
        full_kv_cpu = self.full_kv_pool.get_cpu_copy(indices)
        swa_indices = self.translate_loc_from_full_to_swa(indices.to(torch.int64))
        # Slot 0 is reserved as a dummy slot. Evicted SWA rows leave the out-of-window
        # full KV indices unmapped, so only copy mapped SWA tokens and keep their positions.
        # A shared prefix can own SWA rows below swa_start, which no later token reads.
        swa_mask = swa_indices > 0
        swa_mask[:swa_start] = False
        swa_kv_cpu = self.swa_kv_pool.get_cpu_copy(swa_indices[swa_mask])
        return torch.cat(
            [
                full_kv_cpu.view(torch.uint8).reshape(-1),
                swa_kv_cpu.view(torch.uint8).reshape(-1),
                swa_mask.to(device="cpu", dtype=torch.uint8),
            ]
        )

    def _split_cpu_copy(
        self, kv_cache_cpu: torch.Tensor, num_tokens: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        full_bytes = self.full_kv_pool.cpu_copy_size(num_tokens)
        if (
            not kv_cache_cpu.is_cpu
            or kv_cache_cpu.dtype != torch.uint8
            or not full_bytes + num_tokens <= kv_cache_cpu.numel() <= self.cpu_copy_size(num_tokens)
        ):
            raise ValueError("CPU KV backup does not match the SWA pool and token count.")
        swa_mask = kv_cache_cpu[kv_cache_cpu.numel() - num_tokens :].bool()
        num_swa = int(swa_mask.sum())
        dtype, row_shape = self.swa_kv_pool.cpu_dtype, self.swa_kv_pool.cpu_row_shape
        full_kv_cpu = (
            kv_cache_cpu[:full_bytes]
            .view(dtype)
            .view(2, self.full_layer_nums, num_tokens, *row_shape)
        )
        swa_kv_cpu = (
            kv_cache_cpu[full_bytes : kv_cache_cpu.numel() - num_tokens]
            .view(dtype)
            .view(2, self.swa_layer_nums, num_swa, *row_shape)
        )
        return full_kv_cpu, swa_mask, swa_kv_cpu

    def restore_swa_tokens(self, kv_cache_cpu: torch.Tensor, num_tokens: int) -> int:
        """Count the SWA rows a CPU copy holds, which form a page-aligned suffix."""
        return int(self._split_cpu_copy(kv_cache_cpu, num_tokens)[1].sum())

    def load_cpu_copy(self, cpu_tensors: torch.Tensor, indices: torch.Tensor) -> None:
        # Load KV cache back from CPU to both full and SWA pools
        # Note: indices here are NEW indices (newly allocated), different from get_cpu_copy indices
        full_kv_cpu, old_swa_mask, swa_kv_cpu = self._split_cpu_copy(cpu_tensors, len(indices))
        self.full_kv_pool.load_cpu_copy(full_kv_cpu, indices)

        swa_indices = self.translate_loc_from_full_to_swa(indices.to(torch.int64))
        new_swa_mask = (swa_indices > 0).cpu()
        row_mask = new_swa_mask[old_swa_mask]
        swa_indices = swa_indices[old_swa_mask.to(swa_indices.device)][
            row_mask.to(swa_indices.device)
        ]
        if swa_indices.numel() == 0:
            return
        self.swa_kv_pool.load_cpu_copy(swa_kv_cpu[:, :, row_mask].contiguous(), swa_indices)

    @property
    def device(self) -> torch.device:
        return self.full_kv_pool.device

    @property
    def dtype(self) -> torch.dtype:
        return self.full_kv_pool.dtype

    @property
    def num_layers(self) -> int:
        return self.layer_num
