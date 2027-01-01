"""Hybrid SWA memory components on CPU: allocator, window retirement, admission estimate, CPU copy."""

from __future__ import annotations

from typing import List, Tuple

import loopsgl.core as core
import loopsgl.distributed.info as tp_info
import loopsgl.managers.scheduler_components.cache as cache_module
import pytest
import torch
from loopsgl.core import Req, SamplingParams
from loopsgl.env import ENV
from loopsgl.kvcache.advance import retire_window_rows
from loopsgl.kvcache.allocator.swa import SWATokenToKVPoolAllocator
from loopsgl.kvcache.base import RetractionBackup
from loopsgl.kvcache.prefill_budget import estimate_swa_kv_tokens
from loopsgl.kvcache.sconv_pool import SconvStatePool, SconvType
from loopsgl.kvcache.swa_memory_pool import SWAKVPool
from loopsgl.kvcache.unified_radix_cache import UnifiedCacheHandle
from loopsgl.managers.schedule_batch import ScheduleBatch
from loopsgl.managers.scheduler_components.cache import CacheManager
from loopsgl.managers.scheduler_components.decode import DecodeManager
from loopsgl.managers.scheduler_components.prefill import PrefillManager
from loopsgl.managers.scheduler_components.retraction import RetractionManager
from loopsgl.managers.scheduler_components.table import TableManager

CPU = torch.device("cpu")
SIZE = 64
SIZE_SWA = 32
MAX_LEN = 48
# No SWA location reaches this value.
STALE = 10 * SIZE_SWA


@pytest.fixture(autouse=True)
def single_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tp_info, "_TP_INFO", tp_info.DistributedInfo(0, 1))
    monkeypatch.setattr(core, "_GLOBAL_CTX", None)


def _make_allocator(
    page_size: int, *, size: int = SIZE, size_swa: int = SIZE_SWA
) -> Tuple[SWAKVPool, SWATokenToKVPoolAllocator]:
    pool = SWAKVPool(
        size=size,
        size_swa=size_swa,
        page_size=page_size,
        dtype=torch.float32,
        head_num=1,
        head_dim=2,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        device=CPU,
    )
    allocator = SWATokenToKVPoolAllocator(size, size_swa, page_size, torch.int32, CPU, pool)
    return pool, allocator


def _make_cache_manager(
    page_size: int,
    window: int,
    *,
    size: int = SIZE,
    size_swa: int = SIZE_SWA,
    max_len: int = MAX_LEN,
) -> CacheManager:
    pool, allocator = _make_allocator(page_size, size=size, size_swa=size_swa)
    core.set_global_ctx(core.Context(page_size=page_size))
    page_table = torch.zeros((2, max_len), dtype=torch.int32)
    return CacheManager(
        size // page_size,
        page_size,
        page_table,
        disable_radix_cache=True,
        kv_cache=pool,
        token_to_kv_pool_allocator=allocator,
        sliding_window_size=window,
    )


def _mapping(allocator: SWATokenToKVPoolAllocator, indices: torch.Tensor) -> torch.Tensor:
    return allocator.full_to_swa_index_mapping[indices.to(torch.int64)]


def _admit(cm: CacheManager, length: int, *, row: int = 0, uid: int = 0) -> Req:
    """Give a request length allocated rows in a page-table row."""
    req = Req(
        uid, torch.arange(1, length + 1, dtype=torch.int32), SamplingParams(max_new_tokens=64)
    )
    handle = cm.match_req(req).cuda_handle
    cm.lock(handle)
    req.kv.cache_handle = handle
    req.kv.req_pool_idx = row
    req.device_len = length
    # Write the page table on the host; allocate_paged stages its metadata on a GPU.
    allocated = cm._allocate(length // cm.page_size)
    cm.page_table[row, :length] = allocated
    req.kv.kv_allocated_len = length
    req.kv.kv_committed_len = length
    return req


def _decoding(cm: CacheManager, table: TableManager, kv_len: int, *, uid: int = 0) -> Req:
    """A drained decoding request whose next step writes the KV row at position kv_len."""
    req = _admit(cm, kv_len, row=table.allocate(), uid=uid)
    req.output_ids = [1]
    req.device_len = kv_len + 1
    return req


def _write_page_table_on_host(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    offset = 0
    for row, start, end in allocation_info:
        size = (end - start) * page_size
        page_table[row, start * page_size : end * page_size] = allocated[offset : offset + size]
        offset += size


@pytest.fixture
def host_scheduling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Schedule on the host: the page-table kernel and pinned staging buffers need a GPU."""
    monkeypatch.setattr(cache_module, "_write_page_table", _write_page_table_on_host)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *args, **kwargs: self)


@pytest.mark.parametrize("page_size", [1, 4])
def test_alloc_maps_every_row_and_free_releases_both_pools(page_size: int) -> None:
    _, allocator = _make_allocator(page_size)
    full = allocator.alloc(8)
    assert full is not None and len(full) == 8
    swa = _mapping(allocator, full)
    assert bool((swa > 0).all()) and len(set(swa.tolist())) == 8
    if page_size > 1:
        # Both pools page in step: one full page maps onto one SWA page.
        assert bool((swa.view(-1, page_size) // page_size).diff(dim=1).eq(0).all())
    assert allocator.full_available_size() == SIZE - 8
    assert allocator.swa_available_size() == SIZE_SWA - 8
    assert allocator.alloc(SIZE_SWA) is None  # min(full, SWA) bounds an allocation
    allocator.free(full)
    assert allocator.full_available_size() == SIZE
    assert allocator.swa_available_size() == SIZE_SWA
    assert not bool(_mapping(allocator, full).any())


@pytest.mark.parametrize("page_size", [1, 4])
def test_free_swa_keeps_full_rows(page_size: int) -> None:
    _, allocator = _make_allocator(page_size)
    full = allocator.alloc(12)
    assert full is not None
    allocator.free_swa_segment(full[:8], start_pos=0)
    assert allocator.swa_available_size() == SIZE_SWA - 4
    assert allocator.full_available_size() == SIZE - 12
    assert not bool(_mapping(allocator, full[:8]).any())
    assert bool((_mapping(allocator, full[8:]) > 0).all())
    allocator.free_swa(full[8:])
    assert allocator.swa_available_size() == SIZE_SWA
    allocator.free_full(full)
    assert allocator.full_available_size() == SIZE


@pytest.mark.parametrize("page_size", [1, 4])
def test_free_group_defers_swa_release(page_size: int) -> None:
    _, allocator = _make_allocator(page_size)
    full = allocator.alloc(8)
    assert full is not None
    allocator.free_group_begin()
    allocator.free(full)
    # The mapping clears at once; the rows return when the group ends.
    assert not bool(_mapping(allocator, full).any())
    assert allocator.swa_available_size() == SIZE_SWA - 8
    allocator.free_group_end()
    assert allocator.swa_available_size() == SIZE_SWA
    assert allocator.full_available_size() == SIZE


@pytest.mark.parametrize("page_size", [1, 4])
def test_alloc_swa_tail_maps_only_the_tail(page_size: int) -> None:
    _, allocator = _make_allocator(page_size)
    # Stale entries stand for rows whose earlier owner left a mapping behind.
    allocator.full_to_swa_index_mapping[1:-1] = STALE
    full = allocator.alloc_swa_tail(12, 8)
    assert full is not None and len(full) == 12
    assert not bool(_mapping(allocator, full[:4]).any())
    tail = _mapping(allocator, full[4:])
    assert bool((tail > 0).all()) and bool((tail != STALE).all())
    assert allocator.swa_available_size() == SIZE_SWA - 8
    assert allocator.full_available_size() == SIZE - 12
    assert allocator.alloc_swa_tail(SIZE_SWA, SIZE_SWA) is None
    assert int(allocator.full_to_swa_index_mapping[-1]) == -1


def test_estimate_swa_kv_tokens() -> None:
    def estimate(extend: int, new: int, limit: int | None = None, window: int | None = 10) -> int:
        return estimate_swa_kv_tokens(
            extend, new, sliding_window_size=window, page_size=4, allocation_limit=limit
        )

    assert estimate(8, 5, window=None) == 8 + 5 + 4
    assert estimate(8, 5, window=-1) == 8 + 5 + 4
    assert estimate(8, 1) == 0 + 9 + 4
    assert estimate(8, 5) == 0 + 10 + 4  # the window caps prompt plus decode
    assert estimate(40, 5) == 30 + 10 + 4
    assert estimate(40, 5, limit=16) == 6 + 10 + 4  # only the allocated chunk adds a tail
    assert estimate(40, 0, limit=8) == 0 + 10 + 4
    assert estimate(0, 3) == 0 + 3 + 4


@pytest.mark.parametrize(
    ("page_size", "pre_lens", "expected"),
    [
        # The window spans three pages; boundaries fall mid-page and floor to a page.
        (4, (27, 28, 30, 31), (16, 16, 20, 20)),
        (1, (27, 28, 30, 31), (17, 18, 20, 21)),
    ],
)
def test_retire_window_rows_floors_to_pages(
    page_size: int, pre_lens: Tuple[int, ...], expected: Tuple[int, ...]
) -> None:
    window = 10
    cm = _make_cache_manager(page_size, window)
    allocator = cm.swa_allocator
    assert allocator is not None
    req = _admit(cm, 32)
    row = cm.page_table[0, :32]
    for pre_len, evicted in zip(pre_lens, expected, strict=True):
        retire_window_rows(
            req,
            pre_len,
            sliding_window_size=window,
            page_size=page_size,
            req_to_token=cm.page_table,
            token_to_kv_pool_allocator=allocator,
        )
        assert req.kv.swa_evicted_seqlen == evicted
        assert not bool(_mapping(allocator, row[:evicted]).any())
        assert bool((_mapping(allocator, row[evicted:]) > 0).all())
        assert allocator.swa_available_size() == SIZE_SWA - 32 + evicted
    # The interval postpones eviction until the boundary passes cursor + interval.
    retire_window_rows(
        req,
        40,
        sliding_window_size=window,
        page_size=page_size,
        req_to_token=cm.page_table,
        token_to_kv_pool_allocator=allocator,
        eviction_interval=12,
    )
    assert req.kv.swa_evicted_seqlen == expected[-1]
    cm.release_req(req)
    cm.check_integrity()


@pytest.mark.parametrize("page_size", [1, 4])
def test_maybe_evict_swa_decode_guard(page_size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Decode eviction waits for the first decode batch and measures the host length."""
    monkeypatch.setattr(ENV.SWA_EVICTION_INTERVAL, "value", 1)
    window = 10
    cm = _make_cache_manager(page_size, window)
    req = _admit(cm, 32)
    req.output_ids = [5, 6]  # host length 34; the newest token is the decode input
    batch = ScheduleBatch([req], "decode")

    def evict() -> None:
        batch.maybe_evict_swa(cm, launches_before_result=True, chunked_prefill_size=-1)

    evict()  # decode_batch_idx == 0: the prefill batch may still run
    assert req.kv.swa_evicted_seqlen == 0
    req.decode_batch_idx = 1
    evict()
    assert req.kv.swa_evicted_seqlen == (34 - 1 - window) // page_size * page_size
    cm.release_req(req)
    cm.check_integrity()


@pytest.mark.parametrize("page_size", [1, 4])
@pytest.mark.parametrize("launches_before_result", [False, True])
def test_maybe_evict_swa_extend_guard(
    page_size: int, launches_before_result: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without overlap, a chunk evicts behind its prefix; with overlap, one chunk behind it."""
    monkeypatch.setattr(ENV.SWA_EVICTION_INTERVAL, "value", 1)
    window, chunk = 10, 8
    cm = _make_cache_manager(page_size, window)
    req = _admit(cm, 32)
    batch = ScheduleBatch([req], "prefill")

    def evict() -> None:
        batch.maybe_evict_swa(
            cm, launches_before_result=launches_before_result, chunked_prefill_size=chunk
        )

    req.extend_batch_idx = 1
    evict()
    if launches_before_result:
        # The previous chunk may still read the rows; the third chunk is the first to evict.
        assert req.kv.swa_evicted_seqlen == 0
        req.extend_batch_idx = 2
        evict()
        pre_len = 32 - chunk
    else:
        pre_len = 32
    assert req.kv.swa_evicted_seqlen == (pre_len - window) // page_size * page_size
    cm.release_req(req)
    cm.check_integrity()


@pytest.mark.parametrize("page_size", [1, 4])
def test_cpu_copy_round_trip_with_partial_mask(page_size: int) -> None:
    pool, allocator = _make_allocator(page_size)
    old = allocator.alloc(12)
    assert old is not None
    full_rows = pool.k_cache(0).view(-1, 1, 2)
    swa_rows = pool.k_cache(1).view(-1, 1, 2)
    values = torch.arange(12 * 2, dtype=torch.float32).view(12, 1, 2) + 1
    full_rows[old.long()] = values
    swa_rows[_mapping(allocator, old)] = -values
    # The first page left the window, so the copy holds SWA rows for the last eight only.
    allocator.free_swa_segment(old[:4], start_pos=0)
    backup = pool.get_cpu_copy(old)
    assert pool.restore_swa_tokens(backup, 12) == 8

    new = allocator.alloc_swa_tail(12, 8)
    assert new is not None
    pool.load_cpu_copy(backup, new)
    torch.testing.assert_close(full_rows[new.long()], values)
    torch.testing.assert_close(swa_rows[_mapping(allocator, new[4:])], -values[4:])
    assert not bool(_mapping(allocator, new[:4]).any())


@pytest.mark.parametrize("page_size", [1, 4])
def test_restore_capacity_checks_the_swa_pool(page_size: int) -> None:
    """An idle scheduler rejects a snapshot whose window tail can never fit the SWA pool."""
    cm = _make_cache_manager(page_size, window=SIZE_SWA)
    allocator = cm.swa_allocator
    assert allocator is not None
    req = _admit(cm, SIZE_SWA)
    req.output_ids = [1]
    req.device_len = SIZE_SWA + 1
    backup = cm.token_to_kv_pool_allocator.get_kvcache().get_cpu_copy(cm.page_table[0, :SIZE_SWA])
    cm.release_req(req)
    req.kv.reset_device_state()
    req.kv.retraction_backup = RetractionBackup(backup, SIZE_SWA)
    # The full pool fits the snapshot; the SWA pool lacks the next decode page.
    assert cm.free_size >= SIZE_SWA + page_size
    assert not cm.restore_fits(req, 0, 0.0)
    with pytest.raises(RuntimeError, match="SWA KV cache exhausted"):
        cm.check_restore_capacity(req, 0, 0.0)


@pytest.mark.parametrize("launches_before_result", [False, True])
@pytest.mark.parametrize(("chunk", "max_new_tokens"), [(1024, 512), (8192, 1)])
def test_chunked_prefill_retires_its_window_before_sizing_the_next_chunk(
    launches_before_result: bool, chunk: int, max_new_tokens: int, host_scheduling: None
) -> None:
    """A lone long prompt finishes its chunked prefill in an SWA pool of two windows.

    Its expired window rows fill the pool, so its next chunk fits only after they retire.
    """
    page_size, window, input_len = 16, 1023, 4096
    cm = _make_cache_manager(
        page_size, window, size=8192, size_swa=2048, max_len=input_len + max_new_tokens
    )
    table = TableManager(1, cm.page_table)
    prefill = PrefillManager(cm, table, DecodeManager(), reserve_decode=True, chunk_budget=chunk)
    prompt = torch.arange(1, input_len + 1, dtype=torch.int32)
    req = Req(0, prompt, SamplingParams(max_new_tokens=max_new_tokens))
    prefill.pending_list.append(req)
    in_flight: List[Req] = []  # middle chunks whose results are outstanding
    for _ in range(16):
        if req.device_len > input_len:
            break
        batch = prefill.schedule_next_batch(16384, forward_in_flight=bool(in_flight))
        processed, in_flight = in_flight, []
        if batch is not None:
            # As Scheduler._prepare_batch and Scheduler.run_batch.
            batch.maybe_evict_swa(
                cm, launches_before_result=launches_before_result, chunked_prefill_size=chunk
            )
            cm.allocate_paged(batch.reqs, is_prefill=True)
            batch.count_batch_idx()
            for launched in batch.reqs:
                middle = launched.device_len < launched.input_len
                launched.complete_one(is_middle_chunk=middle)
                if middle:
                    in_flight.append(launched)
        if not launches_before_result:
            # Without overlap scheduling each result is processed before the next schedule.
            processed, in_flight = processed + in_flight, []
        for done in processed:
            done.inflight_middle_chunks -= 1
    assert req.device_len == input_len + 1
    cm.release_req(req)
    cm.check_integrity()


def test_decode_retires_expired_window_rows_before_raising(host_scheduling: None) -> None:
    """A lone decode whose expired window rows cover its next page keeps running."""
    page_size, window, kv_len = 16, 1023, 1152
    cm = _make_cache_manager(page_size, window, size=4096, size_swa=kv_len, max_len=2048)
    table = TableManager(2, cm.page_table)
    decode = DecodeManager()
    req = _decoding(cm, table, kv_len)
    req.decode_batch_idx = 1
    decode.running_reqs = {req}
    assert cm.swa_allocator is not None and cm.swa_allocator.swa_available_size() == 0
    assert decode.retract_decode(cm, table) == []
    assert req.kv.swa_evicted_seqlen == (kv_len - window) // page_size * page_size
    cm.release_req(req)
    cm.check_integrity()


def test_decode_retires_expired_window_rows_before_retracting(host_scheduling: None) -> None:
    """Retiring expired window rows covers the next pages of two decodes without a retraction."""
    page_size, window, kv_len = 16, 1023, 1152
    cm = _make_cache_manager(page_size, window, size=4096, size_swa=2 * kv_len, max_len=2048)
    table = TableManager(2, cm.page_table)
    decode = DecodeManager()
    reqs = [_decoding(cm, table, kv_len, uid=uid) for uid in range(2)]
    for req in reqs:
        req.decode_batch_idx = 1
    decode.running_reqs = set(reqs)
    assert decode.retract_decode(cm, table) == []
    for req in reqs:
        cm.release_req(req)
    cm.check_integrity()


def test_decode_reports_the_swa_pool_when_a_lone_request_cannot_advance(
    host_scheduling: None,
) -> None:
    """Before its first decode batch a request keeps its rows, so the SWA pool stays full."""
    page_size, window, kv_len = 16, 1023, 1152
    cm = _make_cache_manager(page_size, window, size=4096, size_swa=kv_len, max_len=2048)
    table = TableManager(2, cm.page_table)
    decode = DecodeManager()
    req = _decoding(cm, table, kv_len)
    decode.running_reqs = {req}
    with pytest.raises(RuntimeError, match=f"0 of {kv_len} SWA tokens available"):
        decode.retract_decode(cm, table)
    assert req.kv.swa_evicted_seqlen == 0
    cm.release_req(req)
    cm.check_integrity()


def test_retraction_backup_keeps_only_the_live_window(host_scheduling: None) -> None:
    """A request retracted right after its prefill restores into a pool of two windows."""
    page_size, window, kv_len = 16, 1023, 2048
    cm = _make_cache_manager(page_size, window, size=8192, size_swa=kv_len, max_len=4096)
    table = TableManager(2, cm.page_table)
    decode = DecodeManager()
    pool = cm.token_to_kv_pool_allocator.get_kvcache()
    assert isinstance(pool, SWAKVPool)
    retraction = RetractionManager(pool, cm, table, decode, max_cpu_bytes=1 << 30)
    req = _decoding(cm, table, kv_len)
    retraction.retraction_backup(req)
    cm.release_req(req)
    table.free(req.kv.req_pool_idx)
    req.reset_for_retract()
    backup = req.kv.retraction_backup
    assert backup is not None
    live = kv_len - (kv_len - window) // page_size * page_size
    assert pool.restore_swa_tokens(backup.cpu_tensors, kv_len) == live
    assert cm.restore_fits(req, 0, 0.0)
    cm.check_restore_capacity(req, 0, 0.0)
    retraction.clear()
    cm.check_integrity()


def test_restore_counts_a_decode_page_only_when_the_next_token_needs_one() -> None:
    """A snapshot ending mid-page writes its next token into its last restored page."""
    page_size, cached_len = 4, SIZE_SWA - 2
    cm = _make_cache_manager(page_size, window=SIZE_SWA)
    req = _admit(cm, SIZE_SWA)
    req.device_len = cached_len + 1
    backup = cm.token_to_kv_pool_allocator.get_kvcache().get_cpu_copy(cm.page_table[0, :cached_len])
    cm.release_req(req)
    req.kv.reset_device_state()
    req.kv.retraction_backup = RetractionBackup(backup, cached_len)
    # The restored pages fill the SWA pool and also hold the next token.
    assert cm._restore_swa_needed(req, 0) == SIZE_SWA
    assert cm.restore_fits(req, 0, 0.0)
    cm.check_restore_capacity(req, 0, 0.0)


def test_evict_parked_prefill_swa_reclaims_idle_chunks_only() -> None:
    """Parked chunked prefills release expired SWA rows only when no middle chunk is in flight."""
    page_size, window = 4, 8
    cm = _make_cache_manager(page_size, window)
    allocator = cm.swa_allocator
    assert allocator is not None
    req = _admit(cm, 32)
    req.inflight_middle_chunks = 1
    before = allocator.swa_available_size()
    cm.evict_parked_prefill_swa([req])
    assert allocator.swa_available_size() == before
    req.inflight_middle_chunks = 0
    cm.evict_parked_prefill_swa([req])
    assert req.kv.swa_evicted_seqlen == (32 - window) // page_size * page_size
    assert allocator.swa_available_size() > before
    cm.release_req(req)
    cm.check_integrity()


def test_hybrid_radix_decode_releases_expired_prefix_window_locks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode window eviction unlocks expired UnifiedRadixCache prefix pages."""
    monkeypatch.setattr(ENV.SWA_EVICTION_INTERVAL, "value", 4)
    page_size, window = 4, 8
    pool, allocator = _make_allocator(page_size, size=64, size_swa=32)
    core.set_global_ctx(core.Context(page_size=page_size))
    page_table = torch.zeros((2, 48), dtype=torch.int32)
    sconv_pool = SconvStatePool(
        num_layers=1,
        max_running_req=2,
        kernel_size=2,
        dims={SconvType.K: 2},
        dtype=torch.float32,
        device=CPU,
        num_checkpoints=4,
    )
    cm = CacheManager(
        64 // page_size,
        page_size,
        page_table,
        disable_radix_cache=False,
        kv_cache=pool,
        token_to_kv_pool_allocator=allocator,
        sliding_window_size=window,
        sconv_state_pool=sconv_pool,
    )
    # Seed a 16-token cached prefix with a state checkpoint at 16.
    seed = _admit(cm, 16, row=0, uid=0)
    seed.kv.kv_committed_len = 16
    assert cm.track_state(seed, 16) is not None
    cm.cache_req(seed, finished=True)

    # Match the 16-token prefix (lock_start = 8, cached_len = 16) and decode to seqlen = 21.
    req = Req(1, torch.arange(1, 18, dtype=torch.int32), SamplingParams(max_new_tokens=16))
    handle = cm.match_req(req).cuda_handle
    assert isinstance(handle, UnifiedCacheHandle)
    assert handle.cached_len == 16 and handle.swa_lock_start == 8
    cm.lock(handle)
    req.kv.cache_handle = handle
    req.kv.req_pool_idx = 0
    req.kv.kv_committed_len = 16
    req.kv.kv_allocated_len = 16
    req.kv.swa_evicted_seqlen = 16
    page_table[0, :16].copy_(handle.get_matched_indices())
    page_table[0, 16:24] = cm._allocate(2)
    req.kv.kv_allocated_len = 24
    req.device_len = 21
    for tok in range(4):
        req.append_host(100 + tok)
    req.decode_batch_idx = 1

    # At seqlen=21, window=8: floor is 21 - 1 - 8 = 12, which is >= lock_start (8) + interval (4).
    batch = ScheduleBatch(reqs=[req], phase="decode")
    batch.maybe_evict_swa(cm, launches_before_result=False, chunked_prefill_size=0)
    assert isinstance(req.kv.cache_handle, UnifiedCacheHandle)
    assert req.kv.cache_handle.swa_lock_start == 12
    assert cm.hybrid_cache is not None and cm.hybrid_cache.swa is not None
    assert cm.hybrid_cache.swa.protected_size == 4
    cm.release_req(req)
    cm.clear()
