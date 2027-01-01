# Adapted from SGLang v1.0.1: python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py
# and ShortConvHybridAttnBackend in
# python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: the metadata lives on the ForwardBatch, and decode graphs read it from static
# buffers that prepare_for_replay refills, where SGLang records the refill into the graph. The
# host locates the inputs of prefix-cache checkpoints. The prefill graph runner owns the static
# buffers of its graphs, since it captures them before the attention backend exists.
# Removed features: speculative decoding.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F
from sglang.kernels.ops.mamba.inkling_sconv_triton import (
    HIS_SEQ_MINUS_EXT,
    SconvDecodeMetadata,
    SconvExtendMetadata,
    SconvMetadataOut,
    fused_decode_sconv_metadata,
    fused_extend_sconv_metadata,
)

from loopsgl.model_executor.sample import make_device_tensor

from .base import BaseAttnBackend

if TYPE_CHECKING:
    from loopsgl.core import ForwardBatch
    from loopsgl.kvcache.sconv_pool import SconvCheckpoints, SconvStatePool


@dataclass
class InklingShortConvMetadata:
    """The step's conv-state metadata, which every convolution of the step shares."""

    cache_indices: torch.Tensor  # per-request slot ids, int32
    query_start_loc: torch.Tensor  # cu-seqlens, int32
    has_initial_state: torch.Tensor  # whether earlier tokens of the request ran before this step
    precomputed: SconvExtendMetadata | SconvDecodeMetadata
    # The input rows of each checkpoint that a prefill writes for the prefix cache, its slot, and
    # whether the row holds a checkpoint at all.
    track_conv_indices: torch.Tensor | None = None
    track_cache_indices: torch.Tensor | None = None
    track_mask: torch.Tensor | None = None


def _graph_metadata_out(max_bs: int, max_tokens: int, device: torch.device) -> SconvMetadataOut:
    """Allocate the static destinations of the metadata that captured kernels read."""
    return SconvMetadataOut(
        query_start_loc=torch.empty(max_bs + 1, dtype=torch.int32, device=device),
        has_initial_state=torch.empty(max_bs, dtype=torch.bool, device=device),
        cache_mask=torch.empty((max_bs, 1, 1), dtype=torch.bool, device=device),
        safe_idx=torch.empty(max_bs, dtype=torch.int64, device=device),
        cu=torch.empty(max_bs + 1, dtype=torch.int64, device=device),
        si=torch.empty(max_tokens, dtype=torch.int32, device=device),
    )


def _track_rows(plan: SconvCheckpoints | None, width: int) -> list[list[int]]:
    """For each checkpoint of a prefill, its slot and the last flat inputs before it."""
    if plan is None:
        return []
    return [
        [slot, *range(end - width, end)]
        for end, slot in zip(plan.prefill_ends, plan.prefill_dst, strict=True)
    ]


class PrefillGraphSconvMetadata:
    """The convolution metadata that prefill graphs read, in static buffers refilled in place.

    The captured kernels launch over max_req requests, so a smaller batch leaves zero-length rows
    on slot 0, which the kernels skip.
    """

    def __init__(self, state_pool: SconvStatePool, max_req: int, max_tokens: int) -> None:
        self.state_pool = state_pool
        self.max_req = max_req
        self.track_width = state_pool.kernel_size - 1
        device = state_pool.device
        self._cache_indices = torch.zeros(max_req, dtype=torch.int32, device=device)
        self._bufs = _graph_metadata_out(max_req, max_tokens, device)
        self._track_conv_indices = torch.zeros(
            (max_req, self.track_width), dtype=torch.int32, device=device
        )
        self._track_cache_indices = torch.zeros(max_req, dtype=torch.int64, device=device)
        self._track_mask = torch.zeros(max_req, dtype=torch.bool, device=device)

    def refresh(self, batch: ForwardBatch, num_tokens: int) -> None:
        """Refill the buffers for a batch and attach them, for a graph over num_tokens tokens."""
        padding = self.max_req - batch.size
        assert padding >= 0
        self._cache_indices.copy_(
            F.pad(self.state_pool.slots(batch.req_pool_indices), (0, padding))
        )
        # Padding tokens follow the last request, and count as inputs of the last row.
        metadata = fused_extend_sconv_metadata(
            B=self.max_req,
            T=self._bufs["si"].shape[0],
            cache_indices=self._cache_indices,
            his_mode=HIS_SEQ_MINUS_EXT,
            extend_seq_lens=F.pad(batch.extend_lens, (0, padding)),
            his_src=F.pad(batch.seq_lens, (0, padding)),
            out=self._bufs,
        )
        assert metadata is not None, "The prefill graphs have too many request rows."
        query_start_loc, has_initial_state, precomputed = metadata
        # The graphs always launch the checkpoint writes. Every row is refilled, because a row left
        # from an earlier batch would overwrite the checkpoint of that batch.
        rows = [[1, *row] for row in _track_rows(batch.sconv_checkpoints, self.track_width)]
        rows += [[0] * (2 + self.track_width)] * (self.max_req - len(rows))
        track = make_device_tensor(rows, torch.int64, self.state_pool.device)
        self._track_mask.copy_(track[:, 0])
        self._track_cache_indices.copy_(track[:, 1])
        self._track_conv_indices.copy_(track[:, 2:])
        batch.sconv_metadata = InklingShortConvMetadata(
            self._cache_indices,
            query_start_loc,
            has_initial_state,
            SconvExtendMetadata(
                cache_mask=precomputed["cache_mask"],
                safe_idx=precomputed["safe_idx"],
                cu=precomputed["cu"],
                si=precomputed["si"][:num_tokens],
            ),
            self._track_conv_indices,
            self._track_cache_indices,
            self._track_mask,
        )


class ShortConvHybridAttnBackend(BaseAttnBackend):
    """An attention backend that also prepares the short-convolution metadata of each step."""

    def __init__(self, attn_backend: BaseAttnBackend, state_pool: SconvStatePool) -> None:
        self.attn_backend = attn_backend
        self.state_pool = state_pool
        self._graph_cache_indices: torch.Tensor | None = None
        self._graph_bufs: SconvMetadataOut | None = None

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: ForwardBatch,
        *,
        sliding_window_size: int = -1,
    ) -> torch.Tensor:
        return self.attn_backend.forward(
            q, k, v, layer_id, batch, sliding_window_size=sliding_window_size
        )

    def forward_rel_bias(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_bias: torch.Tensor,
        layer_id: int,
        batch: ForwardBatch,
        *,
        sliding_window_size: int = -1,
        decode_epilogue: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.attn_backend.forward_rel_bias(
            q,
            k,
            v,
            rel_bias,
            layer_id,
            batch,
            sliding_window_size=sliding_window_size,
            decode_epilogue=decode_epilogue,
        )

    def prepare_metadata(self, batch: ForwardBatch) -> None:
        self.attn_backend.prepare_metadata(batch)
        if batch.prefill_num_tokens is not None:
            return  # The prefill graph runner refreshes the metadata of its graphs.
        cache_indices = self.state_pool.slots(batch.req_pool_indices)
        if batch.is_decode:
            metadata = fused_decode_sconv_metadata(B=batch.padded_size, cache_indices=cache_indices)
        else:
            metadata = fused_extend_sconv_metadata(
                B=batch.padded_size,
                T=sum(batch.extend_lens_cpu),
                cache_indices=cache_indices,
                his_mode=HIS_SEQ_MINUS_EXT,
                extend_seq_lens=batch.extend_lens,
                his_src=batch.seq_lens,
            )
            assert metadata is not None, "The prefill batch has too many requests."
        batch.sconv_metadata = InklingShortConvMetadata(
            cache_indices, *metadata, *self._prepare_tracking(batch)
        )

    def _prepare_tracking(
        self, batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[None, None, None]:
        """Locate the last inputs before each checkpoint within the flat prefill inputs."""
        rows = _track_rows(batch.sconv_checkpoints, self.state_pool.kernel_size - 1)
        if not rows:
            return None, None, None
        track = make_device_tensor(rows, torch.int64, self.state_pool.device)
        mask = torch.ones(len(rows), dtype=torch.bool, device=self.state_pool.device)
        return track[:, 1:].int(), track[:, 0].contiguous(), mask

    def prepare_core_metadata(self, batch: ForwardBatch, depths: int | torch.Tensor) -> None:
        self.attn_backend.prepare_core_metadata(batch, depths)

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        self.attn_backend.init_capture_graph(max_seq_len, bs_list)
        assert self._graph_bufs is None, "Capture already initialized."
        max_bs, device = max(bs_list), self.state_pool.device
        self._graph_cache_indices = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self._graph_bufs = _graph_metadata_out(max_bs, max_bs, device)

    def _refresh_graph_metadata(self, batch: ForwardBatch) -> None:
        """Refill the static buffers that the decode graphs read."""
        bufs, bs = self._graph_bufs, batch.padded_size
        assert bufs is not None and self._graph_cache_indices is not None
        cache_indices = self._graph_cache_indices[:bs]
        cache_indices.copy_(self.state_pool.slots(batch.req_pool_indices))
        metadata = fused_decode_sconv_metadata(
            B=bs,
            cache_indices=cache_indices,
            out=SconvMetadataOut(
                query_start_loc=bufs["query_start_loc"][: bs + 1],
                has_initial_state=bufs["has_initial_state"][:bs],
                cache_mask=bufs["cache_mask"][:bs],
                safe_idx=bufs["safe_idx"][:bs],
                cu=bufs["cu"][: bs + 1],
                si=bufs["si"][:bs],
            ),
        )
        batch.sconv_metadata = InklingShortConvMetadata(cache_indices, *metadata)

    def prepare_for_capture(self, batch: ForwardBatch) -> None:
        self.attn_backend.prepare_for_capture(batch)
        self._refresh_graph_metadata(batch)

    def prepare_for_replay(self, batch: ForwardBatch) -> None:
        self.attn_backend.prepare_for_replay(batch)
        self._refresh_graph_metadata(batch)
