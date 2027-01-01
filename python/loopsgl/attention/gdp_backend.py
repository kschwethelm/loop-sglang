# Adapted from SGLang v1.0.1: MambaAttnBackendBase and HybridLinearAttnBackend in
# python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: the metadata lives on the ForwardBatch, and decode graphs read the state slots
# from a static buffer that prepare_for_replay refills. The layer launches the kernels itself.
# Removed features: speculative decoding.

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, List

import torch

from loopsgl.kernel.triton.gdp_chunk_prefill import GDPPrefillMetadata
from loopsgl.model_executor.sample import make_device_tensor

from .base import BaseAttnBackend

if TYPE_CHECKING:
    from loopsgl.core import ForwardBatch
    from loopsgl.kvcache.sconv_pool import RecurrentStatePool


@dataclass
class GDPMetadata:
    """The recurrent-state metadata of a step, which every gated delta product layer shares."""

    state_indices: torch.Tensor  # per-request slot ids, int32
    # Only for prefills, whose requests have several tokens each.
    query_start_loc: torch.Tensor | None = None  # cu-seqlens, int32
    has_initial_state: torch.Tensor | None = None  # whether earlier tokens ran before this step
    chunks: GDPPrefillMetadata | None = None
    # Per request, the tokens of this step before its prefix-cache checkpoint, and the slot of the
    # checkpoint, or 0 for none.
    checkpoint_offsets: torch.Tensor | None = None
    checkpoint_indices: torch.Tensor | None = None


class GDPHybridAttnBackend(BaseAttnBackend):
    """An attention backend that also prepares the gated delta product metadata of each step."""

    def __init__(
        self, attn_backend: BaseAttnBackend, state_pool: RecurrentStatePool, num_householder: int
    ) -> None:
        self.attn_backend = attn_backend
        self.state_pool = state_pool
        self.num_householder = num_householder
        self._graph_state_indices: torch.Tensor | None = None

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

    def prepare_metadata(self, batch: ForwardBatch) -> None:
        self.attn_backend.prepare_metadata(batch)
        state_indices = self.state_pool.slots(batch.req_pool_indices)
        if batch.is_decode:
            batch.gdp_metadata = GDPMetadata(state_indices)
            return
        query_start_loc = torch.zeros(
            batch.padded_size + 1, dtype=torch.int32, device=self.state_pool.device
        )
        torch.cumsum(batch.extend_lens, dim=0, out=query_start_loc[1:])
        batch.gdp_metadata = GDPMetadata(
            state_indices,
            query_start_loc,
            batch.seq_lens > batch.extend_lens,
            GDPPrefillMetadata.build(
                batch.extend_lens_cpu, self.num_householder, self.state_pool.device
            ),
            *self._prepare_tracking(batch),
        )

    def _prepare_tracking(
        self, batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Locate the prefix-cache checkpoints within the requests of a prefill."""
        plan = batch.sconv_checkpoints
        if plan is None or not plan.prefill_ends:
            return None, None
        ends = list(accumulate(batch.extend_lens_cpu))
        offsets, slots = [0] * len(ends), [0] * len(ends)
        for checkpoint_end, slot in zip(plan.prefill_ends, plan.prefill_dst, strict=True):
            row = bisect_left(ends, checkpoint_end)
            offsets[row] = checkpoint_end - (ends[row] - batch.extend_lens_cpu[row])
            slots[row] = slot
        track = make_device_tensor([offsets, slots], torch.int32, self.state_pool.device)
        return track[0], track[1]

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        self.attn_backend.init_capture_graph(max_seq_len, bs_list)
        assert self._graph_state_indices is None, "Capture already initialized."
        self._graph_state_indices = torch.zeros(
            max(bs_list), dtype=torch.int32, device=self.state_pool.device
        )

    def _refresh_graph_metadata(self, batch: ForwardBatch) -> None:
        """Refill the static buffer that the decode graphs read."""
        assert self._graph_state_indices is not None
        state_indices = self._graph_state_indices[: batch.padded_size]
        state_indices.copy_(self.state_pool.slots(batch.req_pool_indices))
        batch.gdp_metadata = GDPMetadata(state_indices)

    def prepare_for_capture(self, batch: ForwardBatch) -> None:
        self.attn_backend.prepare_for_capture(batch)
        self._refresh_graph_metadata(batch)

    def prepare_for_replay(self, batch: ForwardBatch) -> None:
        self.attn_backend.prepare_for_replay(batch)
        self._refresh_graph_metadata(batch)
