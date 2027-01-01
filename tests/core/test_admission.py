"""SGLang's new-token-ratio admission on CPU: the ratio tracker, the decode offsets and retraction."""

from __future__ import annotations

from typing import List, Tuple

import loopsgl.core as core
import loopsgl.distributed.info as tp_info
import loopsgl.managers.scheduler_components.cache as cache_module
import pytest
import torch
from loopsgl.core import Req, SamplingParams
from loopsgl.env import ENV
from loopsgl.kvcache.prefill_budget import DecodeProjection, DecodingRequest
from loopsgl.managers.scheduler_components.cache import CacheManager
from loopsgl.managers.scheduler_components.decode import DecodeManager
from loopsgl.managers.scheduler_components.new_token_ratio_tracker import NewTokenRatioTracker
from loopsgl.managers.scheduler_components.prefill import (
    CLIP_MAX_NEW_TOKENS,
    PrefillAdder,
    PrefillManager,
)
from loopsgl.managers.scheduler_components.table import TableManager

PAGE = 16


@pytest.fixture(autouse=True)
def host_scheduling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Schedule on the host: the page-table kernel and pinned staging buffers need a GPU."""

    def write_page_table(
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

    monkeypatch.setattr(tp_info, "_TP_INFO", tp_info.DistributedInfo(0, 1))
    monkeypatch.setattr(core, "_GLOBAL_CTX", None)
    monkeypatch.setattr(cache_module, "_write_page_table", write_page_table)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *args, **kwargs: self)


def _cache(num_tokens: int, max_running: int, max_len: int) -> Tuple[CacheManager, TableManager]:
    core._GLOBAL_CTX = None
    core.set_global_ctx(core.Context(page_size=PAGE))
    page_table = torch.zeros((max_running, max_len), dtype=torch.int32)
    cm = CacheManager(num_tokens // PAGE, PAGE, page_table, disable_radix_cache=True)
    return cm, TableManager(max_running, page_table)


def _req(uid: int, input_len: int, max_new_tokens: int, *, ignore_eos: bool = False) -> Req:
    return Req(
        uid,
        torch.arange(1, input_len + 1, dtype=torch.int32),
        SamplingParams(max_new_tokens=max_new_tokens, ignore_eos=ignore_eos),
    )


def _running(cm: CacheManager, table: TableManager, req: Req, num_generated: int) -> Req:
    """Give req its prompt and num_generated output tokens as a drained decoding request."""
    handle = cm.match_req(req).cuda_handle
    cm.lock(handle)
    req.kv.cache_handle, req.kv.req_pool_idx = handle, table.allocate()
    req.output_ids = [7] * num_generated
    req.device_len = req.total_len
    cm.allocate_paged([req])
    req.kv.kv_committed_len = req.device_len - 1
    return req


def _adder(cm: CacheManager, table: TableManager, ratio: float | None, running: List[Req]):
    return PrefillAdder(
        token_budget=1 << 20,
        chunk_budget=None,
        reserved_size=0,
        cache_manager=cm,
        table_manager=table,
        watermark=0.0,
        has_running_reqs=table.allocated_size > 0,
        reserve_decode=True,
        new_token_ratio=ratio,
        running_reqs=tuple(running),
    )


@pytest.mark.parametrize(("conservativeness", "init"), [(1.0, 0.7), (0.5, 0.35), (2.0, 1.0)])
def test_tracker_decays_to_its_minimum_and_resets(conservativeness: float, init: float) -> None:
    tracker = NewTokenRatioTracker.from_config(conservativeness)
    assert tracker.init == pytest.approx(init) and tracker.current == tracker.init
    assert tracker.min == pytest.approx(init * ENV.MIN_NEW_TOKEN_RATIO_FACTOR.value)
    tracker.decay_step()
    assert tracker.current == pytest.approx(
        init - (init - tracker.min) / ENV.NEW_TOKEN_RATIO_DECAY_STEPS.value
    )
    for _ in range(ENV.NEW_TOKEN_RATIO_DECAY_STEPS.value + 10):
        tracker.decay_step()
    assert tracker.current == pytest.approx(tracker.min)
    tracker.reset()
    assert tracker.current == tracker.init


def test_tracker_estimates_the_ratio_after_retraction() -> None:
    kept = [_req(0, 8, 100), _req(1, 8, 300)]
    kept[0].output_ids, kept[1].output_ids = [1] * 50, [1] * 10
    steps = ENV.RETRACT_DECODE_STEPS.value
    estimate = NewTokenRatioTracker.estimate_new_token_ratio_after_retract(kept)
    assert estimate == pytest.approx((60 + 2 * steps) / 401)
    nearly_done = [_req(0, 8, 10)]
    nearly_done[0].output_ids = [1] * 9
    assert NewTokenRatioTracker.estimate_new_token_ratio_after_retract(nearly_done) == 1.0


def test_running_offset_scales_the_clipped_remaining_output() -> None:
    cm, table = _cache(4096, 4, 64)
    adder = _adder(cm, table, 0.5, [])
    req = _req(0, 8, 100)
    req.output_ids = [1] * 20
    assert adder._get_running_request_total_token_offset(req) == pytest.approx(40)
    # ignore_eos requests run to their limit: no early-EOS discount.
    exact = _req(1, 8, 100, ignore_eos=True)
    exact.output_ids = [1] * 20
    assert adder._get_running_request_total_token_offset(exact) == 80
    long = _req(2, 8, CLIP_MAX_NEW_TOKENS + 1000)
    long.output_ids = [1] * 10
    assert adder._get_running_request_total_token_offset(long) == CLIP_MAX_NEW_TOKENS * 0.5
    assert adder._admitted_decode_tokens(long) == CLIP_MAX_NEW_TOKENS
    assert adder._swa_new_tokens(long) == CLIP_MAX_NEW_TOKENS
    # Remaining, then clipped.
    long.output_ids = [1] * 2000
    assert adder._swa_new_tokens(long) == CLIP_MAX_NEW_TOKENS + 1000 - 2000


def _release(cm: CacheManager, table: TableManager, req: Req) -> None:
    cm.release_req(req)
    table.free(req.kv.req_pool_idx)
    req.kv.reset_device_state()
    req.prepare_for_prefill()


def test_running_offsets_reduce_admission_capacity() -> None:
    """A prompt that fits the pool waits while the running decodes' estimate fills it."""
    cm, table = _cache(1024, 4, 1024)
    running = [_running(cm, table, _req(0, 256, 512), 0)]
    candidate = _req(1, 256, 256)
    # 768 tokens are available; the candidate charges 256 + 256 + one page = 528.
    assert _adder(cm, table, None, running).try_add_one(candidate) is candidate
    _release(cm, table, candidate)
    # 0.5 * 512 for the running request leaves 512.
    assert _adder(cm, table, 0.5, running).try_add_one(candidate) is None
    # 0.4 * 512 leaves 563.
    assert _adder(cm, table, 0.4, running).try_add_one(candidate) is candidate


def test_admission_charges_the_admitted_decode() -> None:
    """Each admission charges its prompt, a page and its clipped output to the total."""
    cm, table = _cache(8192, 8, 512)
    _running(cm, table, _req(0, 16, 64), 0)
    adder = _adder(cm, table, 0.7, [])
    first = _req(1, 120, CLIP_MAX_NEW_TOKENS + 1)
    assert adder.try_add_one(first) is first
    assert adder.memory_budget is not None
    assert adder.memory_budget.total_offset == 128 + PAGE + CLIP_MAX_NEW_TOKENS
    assert adder.memory_budget.current_offset == 128 + PAGE


def test_decode_projection_admits_exact_requests_that_finish_in_turn() -> None:
    """ignore_eos requests decode their whole output; the projection frees finished ones."""
    cm, table = _cache(1024, 4, 1024)
    nearly_done = _running(cm, table, _req(0, 496, 32, ignore_eos=True), 16)
    # A chunked prefill holds 192 rows and decodes nothing yet, leaving 320 available.
    _running(cm, table, _req(1, 192, 1), 0)
    candidate = _req(2, 192, 256, ignore_eos=True)
    adder = _adder(cm, table, 0.7, [nearly_done])
    paged_input = adder._paged_input(candidate, candidate.input_len)
    assert paged_input == 192 + PAGE
    # Charged at once: 17 + 257 = 274, so 482 > 320.
    assert adder._decode_bound(candidate, paged_input).peak_tokens() == 274
    # In turn: both grow by 17 until the running request finishes and frees its 512 rows.
    assert adder._decode_projection(candidate, paged_input, 0).peak_tokens() == 34
    assert adder.try_add_one(candidate) is candidate
    _release(cm, table, candidate)
    # Without ignore_eos the estimate is charged at once: 192 + 256 + 16 > 320 - 16.
    for req in (nearly_done, candidate):
        req.sampling_params.ignore_eos = False
    assert _adder(cm, table, 1.0, [nearly_done]).try_add_one(candidate) is None


def test_no_capacity_after_an_admission_closes_the_pass() -> None:
    """After an admission that leaves no total budget, the pass admits no one, as SGLang's
    budget_state, even a request the decode projection admits."""
    cm, table = _cache(2048, 4, 1024)
    long_running = _running(cm, table, _req(0, 496, 1516, ignore_eos=True), 16)
    first = _req(1, 16, 16, ignore_eos=True)
    second = _req(2, 16, 16, ignore_eos=True)
    adder = _adder(cm, table, 0.7, [long_running])
    assert adder.memory_budget is not None
    # 1536 available, 1500 charged for the running request.
    assert adder.memory_budget.remaining_total == 36
    assert adder.try_add_one(first) is first
    assert adder.memory_budget.remaining_total < 0 and adder.no_token
    paged_input = adder._paged_input(second, second.input_len)
    assert adder.memory_budget._future_fits(0, adder._decode_projection(second, paged_input, 0))
    assert adder.try_add_one(second) is None


def test_decode_projection_peak() -> None:
    """Requests finish fewest tokens left first and free what they hold."""
    requests = [DecodingRequest(10, 100), DecodingRequest(30, 50), DecodingRequest(0, 999)]
    projection = DecodeProjection(requests, paged_input=0, reserve_tokens=1, upfront_tokens=5)
    # Before the first finish both grow by 11; before the second, the last grows by 31
    # after the first freed 100.
    assert projection.peak_tokens() == 5 + max(11 * 2, 31 - 100)
    assert DecodeProjection.at_once(40, paged_input=0, reserve_tokens=1).peak_tokens() == 40


def _simulate(policy: str, *, ignore_eos: bool) -> int:
    """Serve requests on a tight pool as the CB scheduler does and count retractions."""
    num_reqs, input_len, max_new_tokens = 24, 96, 160
    cm, table = _cache(1600, 16, input_len + max_new_tokens + PAGE)
    decode = DecodeManager()
    prefill = PrefillManager(cm, table, decode, reserve_decode=True, chunk_budget=256)
    tracker = NewTokenRatioTracker.from_config(1.0)
    prefill.pending_list = [
        _req(uid, input_len, max_new_tokens, ignore_eos=ignore_eos) for uid in range(num_reqs)
    ]
    finished: List[Req] = []
    retractions = 0
    for _ in range(100_000):
        if len(finished) == num_reqs:
            break
        retracted = decode.retract_decode(cm, table)
        for req in retracted:
            prefill.add_retracted_req(req)
        retractions += len(retracted)
        if retracted:
            tracker.current = NewTokenRatioTracker.estimate_new_token_ratio_after_retract(
                list(decode.running_reqs)
            )
            batch = None
        else:
            reserved = cm.new_pages_required(decode.running_reqs) * PAGE
            batch = prefill.schedule_next_batch(
                1024,
                reserved_size=reserved,
                forward_in_flight=False,
                new_token_ratio=tracker.current if policy == "new_token_ratio" else None,
            )
        if batch is not None:
            reqs = batch.reqs
        else:
            reqs = sorted(decode.running_reqs, key=lambda req: req.uid)
            if not retracted:
                tracker.decay_step()
        cm.allocate_paged(reqs, is_prefill=batch is not None)
        for req in reqs:
            middle = req.device_len < req.input_len
            req.complete_one(is_middle_chunk=middle)
            if middle:
                req.inflight_middle_chunks -= 1
                continue
            req.is_retracted = False
            req.append_host(7)
            if req.remain_len == 0:
                req.finished_reason = "length"
                cm.release_req(req)
                table.free(req.kv.req_pool_idx)
                req.kv.reset_device_state()
                finished.append(req)
        decode.filter_reqs(reqs)
    assert len(finished) == num_reqs
    assert all(req.num_generated_tokens == max_new_tokens for req in finished)
    cm.check_integrity()
    return retractions


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_new_token_ratio_admission_retracts_less_than_greedy(ignore_eos: bool) -> None:
    greedy = _simulate("greedy", ignore_eos=ignore_eos)
    ratio = _simulate("new_token_ratio", ignore_eos=ignore_eos)
    assert greedy > 0 and ratio < greedy
    if ignore_eos:
        # The decode projection admits only what every exact request can finish beside.
        assert ratio == 0


def test_commit_restore_does_not_double_charge_allocated_pages_or_output() -> None:
    """Restored requests charge only remaining decode tokens because their KV is already allocated."""
    cm, table = _cache(1024, 4, 512)
    req = _req(0, 128, 200)
    req.output_ids = [7] * 50
    adder = _adder(cm, table, 0.7, [])
    assert adder.memory_budget is not None
    # Simulate retraction_restore having already allocated req's pages from cm.
    _running(cm, table, req, 50)
    available_after_restore = cm.available_size
    adder.commit_restore(req)
    assert adder.memory_budget.current_offset == 0
    assert adder.memory_budget.total_offset == 150
    assert adder.memory_budget.remaining_total == available_after_restore - 150
    assert not adder.no_token
