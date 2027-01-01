# CPU KV copy methods and the MXFP8 pool adapted from SGLang's memory_pool.py (v1.0.1).
# Removed features of the MXFP8 pool: the SM100 path, which quantizes queries, page sizes other than
# 128, move_kv_cache, and custom memory pools.
# Copyright 2023-2024 SGLang Team.
# Licensed under the Apache License, Version 2.0.
# See LICENSES/sglang.txt in the repository root.

from __future__ import annotations

from typing import Tuple

import torch

from loopsgl.distributed import get_tp_info
from loopsgl.utils import div_even

from .base import BaseKVCachePool


class MHAKVCache(BaseKVCachePool):
    """
    Base class for key-value caches.
    This class defines the interface for key-value caches used in LLMs.
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        tp_info = get_tp_info()
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        # Attention kernels multiply whole blocks of values by the weights, including rows that are
        # not written yet. Their weight is 0, but a NaN or Inf in them would still reach the output.
        self._kv_buffer = torch.zeros(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)
        self._row_bytes = local_kv_heads * head_dim * dtype.itemsize
        self._cpu_offloading_chunk_size = max(1, (64 * 1024**2) // self._row_bytes)

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from loopsgl.kernel import store_cache

        store_cache(
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
            row_bytes=self._row_bytes,
        )

    @property
    def cpu_dtype(self) -> torch.dtype:
        return self.dtype

    @property
    def cpu_row_shape(self) -> Tuple[int, int]:
        """The shape of K or V of one token and layer in a CPU copy."""
        return self._storage_shape[1:]

    def _read_rows(self, kv_index: int, layer_id: int, indices: torch.Tensor) -> torch.Tensor:
        return self._kv_buffer[kv_index][layer_id].view(self._storage_shape)[indices]

    def _write_rows(
        self, kv_index: int, layer_id: int, indices: torch.Tensor, rows: torch.Tensor
    ) -> None:
        self._kv_buffer[kv_index][layer_id].view(self._storage_shape)[indices] = rows

    def cpu_copy_size(self, num_tokens: int) -> int:
        heads, width = self.cpu_row_shape
        return 2 * self.num_layers * num_tokens * heads * width * self.cpu_dtype.itemsize

    def get_cpu_copy(self, indices: torch.Tensor) -> torch.Tensor:
        """Snapshot every KV layer in token order, with bounded device staging space."""
        indices = indices.to(device=self.device, dtype=torch.int64)
        shape = (2, self.num_layers, len(indices), *self.cpu_row_shape)
        cpu_tensors = torch.empty(shape, dtype=self.cpu_dtype, device="cpu")
        chunk_size = self._cpu_offloading_chunk_size
        for kv_index in range(2):
            for layer_id in range(self.num_layers):
                for start in range(0, len(indices), chunk_size):
                    end = start + chunk_size
                    rows = self._read_rows(kv_index, layer_id, indices[start:end])
                    cpu_tensors[kv_index, layer_id, start:end].copy_(rows, non_blocking=False)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        return cpu_tensors

    def load_cpu_copy(self, cpu_tensors: torch.Tensor, indices: torch.Tensor) -> None:
        """Restore exact KV values into new token locations before releasing the backup."""
        expected_shape = (2, self.num_layers, len(indices), *self.cpu_row_shape)
        if (
            not cpu_tensors.is_cpu
            or cpu_tensors.dtype != self.cpu_dtype
            or tuple(cpu_tensors.shape) != expected_shape
        ):
            raise ValueError("CPU KV backup does not match the destination pool and token count.")
        indices = indices.to(device=self.device, dtype=torch.int64)
        chunk_size = self._cpu_offloading_chunk_size
        for kv_index in range(2):
            for layer_id in range(self.num_layers):
                for start in range(0, len(indices), chunk_size):
                    end = start + chunk_size
                    rows = cpu_tensors[kv_index, layer_id, start:end].to(self.device)
                    self._write_rows(kv_index, layer_id, indices[start:end], rows)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    # Host cache: K and V of all layers of a token as one row of bytes.
    @property
    def host_row_bytes(self) -> int:
        return self.cpu_copy_size(1)

    @property
    def num_host_rows(self) -> int:
        return self._storage_shape[0]

    def _read_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        """Return K and V of tokens as [2, layers, tokens, *cpu_row_shape]."""
        return self._kv_buffer.view(2, self.num_layers, *self._storage_shape)[:, :, indices]

    def _write_tokens(self, indices: torch.Tensor, rows: torch.Tensor) -> None:
        self._kv_buffer.view(2, self.num_layers, *self._storage_shape)[:, :, indices] = rows

    def read_host_rows(self, indices: torch.Tensor) -> torch.Tensor:
        rows = self._read_tokens(indices.to(torch.int64)).permute(2, 0, 1, 3, 4)
        return rows.contiguous().view(torch.uint8).view(len(indices), -1)

    def write_host_rows(self, indices: torch.Tensor, rows: torch.Tensor) -> None:
        shape = (len(indices), 2, self.num_layers, *self.cpu_row_shape)
        self._write_tokens(
            indices.to(torch.int64), rows.view(self.cpu_dtype).view(shape).permute(1, 2, 0, 3, 4)
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers


class MHAKVCacheMXFP8(MHAKVCache):
    """K and V as FP8 E4M3 with one UE8M0 scale per 32 elements, for SM90.

    The scales of a page are interleaved per head as (32, 4, head_dim // 32), the layout that the
    kernels read. Decode reads this pool; prefill reads a BF16 copy, which all layers share.
    """

    SCALE_BLOCK_SIZE = 32
    PAGE_SIZE = 128
    HEAD_DIM = 128

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if page_size != self.PAGE_SIZE or head_dim != self.HEAD_DIM or dtype != torch.bfloat16:
            raise ValueError(
                f"The MXFP8 KV cache requires pages of {self.PAGE_SIZE} tokens, a head dimension "
                f"of {self.HEAD_DIM} and a BF16 model."
            )
        super().__init__(
            num_kv_heads, num_layers, head_dim, num_pages, page_size, torch.float8_e4m3fn, device
        )
        _, heads, _ = self._storage_shape
        self._scale_dim = head_dim // self.SCALE_BLOCK_SIZE
        # An uninitialized scale could be NaN, and the kernels read whole pages.
        self._scale_buffer = torch.zeros(
            (
                2,
                num_layers,
                num_pages,
                heads,
                self.SCALE_BLOCK_SIZE,
                page_size // self.SCALE_BLOCK_SIZE,
                self._scale_dim,
            ),
            dtype=torch.float8_e8m0fnu,
            device=device,
        )
        workspace_layers = 2 if num_layers else 0
        self._workspace = torch.zeros(
            (workspace_layers, *self._storage_shape), dtype=dtype, device=device
        )

    @classmethod
    def row_bytes(cls, num_kv_heads: int, head_dim: int) -> int:
        """The bytes of K and V of one token and layer, with their scales."""
        return 2 * num_kv_heads * (head_dim + head_dim // cls.SCALE_BLOCK_SIZE)

    def kv_scales(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._scale_buffer[0, index], self._scale_buffer[1, index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8

        k_scale, v_scale = self.kv_scales(layer_id)
        quant_store_kv_mxfp8(
            k.view(-1, *self._storage_shape[1:]),
            v.view(-1, *self._storage_shape[1:]),
            out_loc,
            self._k_buffer[layer_id].view(self._storage_shape),
            self._v_buffer[layer_id].view(self._storage_shape),
            k_scale,
            v_scale,
            page_size=self.PAGE_SIZE,
        )

    def dequantize(
        self,
        index: int,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        window_left: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Copy the pages that one paged attention call reads to the BF16 workspace."""
        from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import mxfp8_dequant_paged

        k_scale, v_scale = self.kv_scales(index)
        k_out, v_out = self._workspace
        mxfp8_dequant_paged(
            k_cache=self._k_buffer[index].view(self._storage_shape),
            v_cache=self._v_buffer[index].view(self._storage_shape),
            k_scale=k_scale,
            v_scale=v_scale,
            k_out=k_out,
            v_out=v_out,
            page_table=page_table,
            seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            window_left=window_left,
        )
        paged_shape = self._k_buffer.shape[1:]
        return k_out.view(paged_shape), v_out.view(paged_shape)

    # A CPU copy holds the scales of a token behind its elements, both as bytes.
    @property
    def cpu_dtype(self) -> torch.dtype:
        return torch.uint8

    @property
    def cpu_row_shape(self) -> Tuple[int, int]:
        _, heads, head_dim = self._storage_shape
        return heads, head_dim + self._scale_dim

    def _scale_words(self, kv_index: int, layer_id: int) -> torch.Tensor:
        """The scales of a layer as one 32-bit word per page, head and in-page position."""
        scales = self._scale_buffer[kv_index, layer_id]
        return scales.reshape(*scales.shape[:2], -1).view(torch.int32)

    def _scale_word_index(self, indices: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        offset = indices % self.PAGE_SIZE
        block = self.SCALE_BLOCK_SIZE
        word = (offset % block) * (self.PAGE_SIZE // block) + offset // block
        heads = torch.arange(self._storage_shape[1], device=indices.device)
        return (indices // self.PAGE_SIZE)[:, None], heads[None, :], word[:, None]

    def _read_rows(self, kv_index: int, layer_id: int, indices: torch.Tensor) -> torch.Tensor:
        rows = super()._read_rows(kv_index, layer_id, indices).view(torch.uint8)
        words = self._scale_words(kv_index, layer_id)[self._scale_word_index(indices)]
        return torch.cat([rows, words.unsqueeze(-1).view(torch.uint8)], dim=-1)

    def _write_rows(
        self, kv_index: int, layer_id: int, indices: torch.Tensor, rows: torch.Tensor
    ) -> None:
        head_dim = self._storage_shape[-1]
        elements = rows[..., :head_dim].contiguous().view(self.dtype)
        super()._write_rows(kv_index, layer_id, indices, elements)
        words = rows[..., head_dim:].contiguous().view(torch.int32).squeeze(-1)
        self._scale_words(kv_index, layer_id)[self._scale_word_index(indices)] = words

    def _scale_tokens(self) -> torch.Tensor:
        """The scales as [2, layers, pages, heads, 32-bit words]."""
        scales = self._scale_buffer
        return scales.reshape(*scales.shape[:4], -1).view(torch.int32)

    def _read_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        rows = super()._read_tokens(indices).view(torch.uint8)
        words = self._scale_tokens()[:, :, *self._scale_word_index(indices)]
        return torch.cat([rows, words.unsqueeze(-1).view(torch.uint8)], dim=-1)

    def _write_tokens(self, indices: torch.Tensor, rows: torch.Tensor) -> None:
        head_dim = self._storage_shape[-1]
        super()._write_tokens(indices, rows[..., :head_dim].contiguous().view(self.dtype))
        words = rows[..., head_dim:].contiguous().view(torch.int32).squeeze(-1)
        self._scale_tokens()[:, :, *self._scale_word_index(indices)] = words
