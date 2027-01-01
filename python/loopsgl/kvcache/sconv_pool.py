# Adapted from SGLang v1.0.1: the conv states of MambaPool in
# python/sglang/srt/mem_cache/memory_pool.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: the slots of running requests follow from the request pool index, so only the
# checkpoints of the prefix cache need an allocator. A looped layer keeps one state per visit, at
# the index of the KV cache layer of that visit.
# Removed features: SSM states and speculative decoding.

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List

import torch

# As SGLang's default --mamba-track-interval.
MAMBA_TRACK_INTERVAL = 256


def sconv_track_interval(page_size: int) -> int:
    """The tokens between the checkpoints of a decoding request, in whole pages."""
    return -(-MAMBA_TRACK_INTERVAL // page_size) * page_size


class SconvType(IntEnum):
    K = 0
    V = 1
    ATTN = 2
    MLP = 3


@dataclass
class SconvCheckpoints:
    """The state copies of one forward, as slots of the pool."""

    # Copied before the forward: from the checkpoint of a matched prefix to the request.
    restore_src: List[int] = field(default_factory=list)
    restore_dst: List[int] = field(default_factory=list)
    # Written by a prefill at the end of a page within its tokens: the flat input position after
    # each checkpoint, and its slot.
    prefill_ends: List[int] = field(default_factory=list)
    prefill_dst: List[int] = field(default_factory=list)
    # Copied after a decode step: from the request to its checkpoint.
    decode_src: List[int] = field(default_factory=list)
    decode_dst: List[int] = field(default_factory=list)


class SconvStatePool:
    """The last inputs of every short convolution, for each request and prefix-cache checkpoint.

    Slot 0 belongs to no request: the padding rows of decode graphs carry it, and the kernels skip it.
    The slots of the requests follow, and then those of the checkpoints.
    """

    def __init__(
        self,
        num_layers: int,
        max_running_req: int,
        kernel_size: int,
        dims: Mapping[SconvType, int],
        dtype: torch.dtype,
        device: torch.device,
        num_checkpoints: int = 0,
    ) -> None:
        self.num_request_slots = max_running_req + 1
        self.num_checkpoints = num_checkpoints
        self.num_slots = self.num_request_slots + num_checkpoints
        self.kernel_size = kernel_size
        self.free_slots: List[int] = list(range(self.num_request_slots, self.num_slots))
        self.device = device
        self._states = {
            stream: torch.zeros(
                (num_layers, self.num_slots, kernel_size - 1, dim), dtype=dtype, device=device
            )
            for stream, dim in dims.items()
        }

    def state(self, stream: SconvType, layer_id: int) -> torch.Tensor:
        """Return one stream of a layer as [slots, kernel_size - 1, dim]."""
        return self._states[stream][layer_id]

    def slots(self, req_pool_indices: torch.Tensor) -> torch.Tensor:
        """Map request pool indices to slots, and the padding request, whose index is the last,
        to slot 0."""
        return ((req_pool_indices + 1) % self.num_request_slots).to(torch.int32)

    def request_slot(self, req_pool_idx: int) -> int:
        return (req_pool_idx + 1) % self.num_request_slots

    def alloc_slot(self) -> int | None:
        """Take a slot for a checkpoint, or None when the prefix cache holds all of them."""
        return self.free_slots.pop() if self.free_slots else None

    def free_slot(self, slot: int) -> None:
        assert self.num_request_slots <= slot < self.num_slots and slot not in self.free_slots
        self.free_slots.append(slot)

    def copy_slots(self, src: List[int], dst: List[int]) -> None:
        if not src:
            return
        from loopsgl.model_executor.sample import make_device_tensor

        src_slots, dst_slots = make_device_tensor([src, dst], torch.int64, self.device)
        for state in self._states.values():
            state[:, dst_slots] = state[:, src_slots]

    @property
    def nbytes(self) -> int:
        return sum(state.nbytes for state in self._states.values())

    @property
    def cpu_copy_size(self) -> int:
        """The number of bytes in the CPU copy of one request."""
        return self.nbytes // self.num_slots

    def get_cpu_copy(self, req_pool_idx: int) -> torch.Tensor:
        slot = self.request_slot(req_pool_idx)
        return torch.cat(
            [state[:, slot].reshape(-1).view(torch.uint8) for state in self._states.values()]
        ).cpu()

    def load_cpu_copy(self, cpu_tensors: torch.Tensor, req_pool_idx: int) -> None:
        assert cpu_tensors.numel() == self.cpu_copy_size
        slot = self.request_slot(req_pool_idx)
        offset = 0
        for state in self._states.values():
            target = state[:, slot]
            source = cpu_tensors[offset : offset + target.nbytes]
            target.copy_(source.view(target.dtype).view(target.shape))
            offset += target.nbytes
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
