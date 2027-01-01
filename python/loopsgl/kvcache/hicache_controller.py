# Adapted from SGLang v1.0.1: HybridCacheController in
# python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py, PoolTransfer in
# mem_cache/hicache_storage.py and the host pools in mem_cache/pool_host/.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: one stream runs all copies in the order of their submission. A load can therefore
# follow the backup that it reads, and a backup can reuse the host rows of an earlier load, without
# waiting for either on the CPU. SGLang acknowledges finished copies and agrees on them across
# ranks; here no decision depends on the progress of a copy, so all ranks decide the same.
# Removed features: storage backends, layer-wise loading and host pools shared between ranks.

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Protocol, Sequence, Tuple

import torch

STAGING_BYTES = 64 * 1024**2


class DevicePool(Protocol):
    """A GPU pool whose rows (tokens or states) can be read and written as bytes."""

    @property
    def host_row_bytes(self) -> int: ...

    @property
    def num_host_rows(self) -> int: ...

    def read_host_rows(self, indices: torch.Tensor) -> torch.Tensor: ...

    def write_host_rows(self, indices: torch.Tensor, rows: torch.Tensor) -> None: ...


class HostRows(NamedTuple):
    """Rows of a host pool, as (start, length) runs in token order."""

    runs: Tuple[Tuple[int, int], ...]

    @property
    def size(self) -> int:
        return sum(length for _, length in self.runs)

    def split(self, pos: int) -> Tuple[HostRows, HostRows]:
        head: List[Tuple[int, int]] = []
        tail: List[Tuple[int, int]] = []
        for start, length in self.runs:
            cut = min(max(pos, 0), length)
            if cut > 0:
                head.append((start, cut))
            if cut < length:
                tail.append((start + cut, length - cut))
            pos -= length
        return HostRows(tuple(head)), HostRows(tuple(tail))


class HostPool:
    """Pinned CPU memory for the rows of one device pool.

    Each row is contiguous, so a run of rows takes one copy. The allocator prefers a single run.
    """

    def __init__(self, device_pool: DevicePool, num_rows: int, pin_memory: bool) -> None:
        self.device_pool = device_pool
        self.num_rows = num_rows
        self.buffer = torch.empty(
            (num_rows, device_pool.host_row_bytes), dtype=torch.uint8, pin_memory=pin_memory
        )
        self.clear()

    def clear(self) -> None:
        self.available_size = 0
        self._by_size: List[Tuple[int, int]] = []
        self._length_at: Dict[int, int] = {}
        self._start_before: Dict[int, int] = {}
        if self.num_rows:
            self._add_run(0, self.num_rows)

    def _add_run(self, start: int, length: int) -> None:
        insort(self._by_size, (length, start))
        self._length_at[start] = length
        self._start_before[start + length] = start
        self.available_size += length

    def _remove_run(self, start: int) -> int:
        length = self._length_at.pop(start)
        del self._start_before[start + length]
        del self._by_size[bisect_left(self._by_size, (length, start))]
        self.available_size -= length
        return length

    def alloc(self, num_rows: int) -> HostRows | None:
        if num_rows > self.available_size:
            return None
        runs = []
        while num_rows > 0:
            # The smallest run that fits, or the largest one.
            index = min(bisect_left(self._by_size, (num_rows, 0)), len(self._by_size) - 1)
            start = self._by_size[index][1]
            length = self._remove_run(start)
            taken = min(length, num_rows)
            if taken < length:
                self._add_run(start + taken, length - taken)
            runs.append((start, taken))
            num_rows -= taken
        return HostRows(tuple(runs))

    def free(self, rows: HostRows) -> None:
        for start, length in rows.runs:
            if (before := self._start_before.get(start)) is not None:
                length += self._remove_run(before)
                start = before
            if start + length in self._length_at:
                length += self._remove_run(start + length)
            self._add_run(start, length)


@dataclass(frozen=True)
class PoolTransfer:
    """Rows of one pool to copy between the device and the host."""

    host_pool: HostPool
    device_indices: torch.Tensor
    host_rows: HostRows


class HiCacheController:
    """Copies rows between the device pools and their host pools.

    streams are all streams that read or write rows of the device pools, or that produce the
    indices of a transfer.
    """

    def __init__(self, device: torch.device, streams: Sequence[torch.cuda.Stream] = ()) -> None:
        self.streams = tuple(streams)
        self.copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def backup(self, transfers: Sequence[PoolTransfer]) -> torch.cuda.Event | None:
        """Copy rows to the host after all launched work, which may still write them.

        The device rows must not be written again before wait_backup() for the returned event.
        """
        return self._submit(transfers, to_host=True)

    def load(self, transfers: Sequence[PoolTransfer]) -> None:
        """Copy rows to the device, after all launched work and before any later work."""
        event = self._submit(transfers, to_host=False)
        if event is not None:
            for stream in self.streams:
                stream.wait_event(event)

    def wait_backup(self, event: torch.cuda.Event | None) -> None:
        """Let later work wait until a backup has read its rows, so that it may write them."""
        if event is not None and not event.query():
            for stream in self.streams:
                stream.wait_event(event)

    def synchronize(self) -> None:
        if self.copy_stream is not None:
            self.copy_stream.synchronize()

    def _submit(
        self, transfers: Sequence[PoolTransfer], *, to_host: bool
    ) -> torch.cuda.Event | None:
        if self.copy_stream is None:
            for transfer in transfers:
                self._copy(transfer, to_host)
            return None
        for stream in self.streams:
            self.copy_stream.wait_stream(stream)
        with torch.cuda.stream(self.copy_stream):
            for transfer in transfers:
                transfer.device_indices.record_stream(self.copy_stream)
                self._copy(transfer, to_host)
        return self.copy_stream.record_event()

    @staticmethod
    def _copy(transfer: PoolTransfer, to_host: bool) -> None:
        pool, buffer = transfer.host_pool.device_pool, transfer.host_pool.buffer
        assert len(transfer.device_indices) == transfer.host_rows.size
        chunk = max(1, STAGING_BYTES // pool.host_row_bytes)
        offset = 0
        for start, length in transfer.host_rows.runs:
            for done in range(0, length, chunk):
                size = min(chunk, length - done)
                host = buffer[start + done : start + done + size]
                indices = transfer.device_indices[offset : offset + size]
                if to_host:
                    host.copy_(pool.read_host_rows(indices), non_blocking=True)
                else:
                    pool.write_host_rows(indices, host.to(indices.device, non_blocking=True))
                offset += size
