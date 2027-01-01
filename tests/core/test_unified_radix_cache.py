"""Random requests through the real admission, prefix cache, retraction and result code.

A simulated model writes the hash of a request's tokens up to each position into the KV rows and
states of that position. It reads the hashes back before it uses them, so every row or state that
was evicted, copied or shared wrongly is detected. The next token follows from the hash as well.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterator, List, Sequence, Tuple

import loopsgl.core as core
import loopsgl.distributed.info as tp_info
import loopsgl.kvcache.sconv_pool as state_pool_module
import loopsgl.kvcache.unified_radix_cache as cache_module
import loopsgl.managers.scheduler_components.cache as cache_manager_module
import pytest
import torch
from loopsgl.core import Req, SamplingParams
from loopsgl.kvcache import create_token_to_kv_pool_allocator
from loopsgl.kvcache.allocator.swa import SWATokenToKVPoolAllocator
from loopsgl.kvcache.hicache_controller import (
    DevicePool,
    HiCacheController,
    HostPool,
    HostRows,
    PoolTransfer,
)
from loopsgl.kvcache.mha_pool import MHAKVCache, MHAKVCacheMXFP8
from loopsgl.kvcache.sconv_pool import (
    GDPStateType,
    RecurrentStatePool,
    SconvCheckpoints,
    SconvStatePool,
    SconvType,
    sconv_track_interval,
)
from loopsgl.kvcache.swa_memory_pool import SWAKVPool
from loopsgl.kvcache.unified_cache.components import ComponentType
from loopsgl.managers.schedule_batch import ScheduleBatch
from loopsgl.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from loopsgl.managers.scheduler_components.cache import CacheManager
from loopsgl.managers.scheduler_components.decode import DecodeManager
from loopsgl.managers.scheduler_components.prefill import PrefillManager
from loopsgl.managers.scheduler_components.retraction import RetractionManager
from loopsgl.managers.scheduler_components.table import TableManager

MAX_LEN = 160
EOS = 3
# The seeds above 20 reach rare cases: they fail without the lock of a state that a request will
# resume from, or without the lock of host rows during a load.
SEEDS = (*range(20), 21, 40, 159, 161, 162, 187)
CUDA_SEEDS = range(6)
# These seeds take other decisions if windows are released in the order of a set.
SET_ORDER_SEEDS = (80, 83, 101, 192, 249)
# In these cases a partly prefilled prompt blocks the last decoding request.
SMALL_WINDOW_SEEDS = (10, 19, 26, 28, 37, 95, 113, 126, 127, 201, 252, 255)
# In the first case the decoding requests take the room of a partly prefilled prompt.
SMALL_FULL_SEEDS = (1229, *range(6))
# Without the lower bound of an insertion, a request frees pages that the prefix cache owns.
PROMPT_CACHE_SEEDS = (43, 90, 127, 328, 336, 377)
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


@pytest.fixture
def device(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> torch.device:
    """Replace the CUDA-only parts of the scheduler for tests on the CPU."""
    monkeypatch.setattr(tp_info, "_TP_INFO", tp_info.DistributedInfo(0, 1))
    monkeypatch.setattr(core, "_GLOBAL_CTX", None)
    device = torch.device(request.param)
    if device.type == "cpu":
        create_tensor = torch.tensor

        def write_page_table(
            page_table: torch.Tensor,
            allocated: torch.Tensor,
            allocation_info: List[Tuple[int, int, int]],
            page_size: int,
        ) -> None:
            offset = 0
            for row, start, end in allocation_info:
                size = (end - start) * page_size
                page_table[row, start * page_size : end * page_size] = allocated[
                    offset : offset + size
                ]
                offset += size

        monkeypatch.setattr(cache_manager_module, "_write_page_table", write_page_table)
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *args, **kwargs: self)
        monkeypatch.setattr(
            torch, "tensor", lambda *args, pin_memory=False, **kw: create_tensor(*args, **kw)
        )
    return device


class _LateController(HiCacheController):
    """Copies as late as a stream may: on the CPU when something waits for a copy or loads rows,
    and on the GPU behind other work of the copy stream."""

    def __init__(self, engine: _Engine) -> None:
        super().__init__(engine.device, engine.streams)
        self.engine = engine
        self.queue: List[Tuple[int, _Forward | None, PoolTransfer]] = []
        self.num_backups = self.num_loads = 0

    def backup(self, transfers: Sequence[PoolTransfer]) -> Any:
        self.num_backups += 1
        if self.copy_stream is not None:
            return super().backup(transfers)
        # The copy follows the forwards launched so far, and may follow later ones.
        self.queue += [(self.num_backups, self.engine.latest, transfer) for transfer in transfers]
        return self.num_backups

    def wait_backup(self, event: Any) -> None:
        if self.copy_stream is not None:
            return super().wait_backup(event)
        while self.queue and self.queue[0][0] <= event:
            _, forward, transfer = self.queue.pop(0)
            if forward is not None:
                forward.run()
            self._copy(transfer, True)

    def load(self, transfers: Sequence[PoolTransfer]) -> None:
        self.num_loads += 1
        if self.copy_stream is None:
            self.wait_backup(self.num_backups)
            self.engine.wait_for_model()
        super().load(transfers)

    def _copy(self, transfer: PoolTransfer, to_host: bool) -> None:  # type: ignore[override]
        if self.copy_stream is not None:
            torch.mm(self.engine.other_work, self.engine.other_work)
        HiCacheController._copy(transfer, to_host)


def _prefix_hashes(tokens: Sequence[int]) -> List[int]:
    hashes, value = [], 7
    for token in tokens:
        value = (value * 1000003 + token + 1) % ((1 << 40) - 87)
        hashes.append(value)
    return hashes


def _next_token(prefix_hash: int) -> int:
    return EOS if prefix_hash % 61 == 0 else 4 + prefix_hash % 61 % 5


@dataclass
class _ForwardInput:
    """What the forward knows of a request at its launch."""

    pool_idx: int
    start: int
    end: int
    # The hashes of the prefixes, as the contents of the rows.
    expected: torch.Tensor


class _Forward:
    """A forward of the simulated model, which reads and writes KV rows and states.

    On the CPU it runs as late as the model stream may: when something waits for it.
    """

    def __init__(self, engine: _Engine, batch: ScheduleBatch, plan: SconvCheckpoints) -> None:
        self.engine, self.plan, self.previous = engine, plan, engine.latest
        self.reqs = tuple(batch.reqs)
        self.batch = SimpleNamespace(is_prefill=batch.is_prefill)
        self.inputs: List[_ForwardInput] = []
        self.next_tokens: List[int] = []
        for req in batch.reqs:
            assert req.kv.req_pool_idx is not None
            hashes = _prefix_hashes(engine.tokens[req.uid][: req.device_len])
            expected = torch.tensor(hashes, dtype=torch.float64, device=engine.device)
            self.inputs.append(
                _ForwardInput(
                    req.kv.req_pool_idx, req.kv.kv_committed_len, req.device_len, expected
                )
            )
            self.next_tokens.append(_next_token(hashes[-1]))
        self.is_middle_chunks = tuple(
            batch.is_prefill and req.device_len < req.input_len for req in batch.reqs
        )
        self.rows: List[Tuple[torch.Tensor, torch.Tensor]] | None = None
        self.done = False
        self.metadata_ready: torch.cuda.Event | None = None
        self.done_event: torch.cuda.Event | None = None
        if engine.streams:
            scheduler_stream, model_stream = engine.streams
            model_stream.wait_stream(scheduler_stream)
            with torch.cuda.stream(model_stream):
                self.read_metadata()
                self.metadata_ready = model_stream.record_event()
                torch.mm(engine.other_work, engine.other_work)
                self.run()
                for item in self.inputs:
                    item.expected.record_stream(model_stream)
                self.done_event = model_stream.record_event()

    def read_metadata(self) -> None:
        """Read the rows of the requests, which the scheduler may remap after this."""
        if self.rows is not None:
            return
        engine, self.rows = self.engine, []
        for item in self.inputs:
            rows = engine.cache.page_table[item.pool_idx, : item.end].long()
            mapping = engine.allocator.full_to_swa_index_mapping if engine.hybrid else None
            self.rows.append((rows, rows if mapping is None else mapping[rows]))

    def run(self) -> None:
        if self.done:
            return
        if self.previous is not None:
            self.previous.run()
        self.done, self.previous = True, None
        self.read_metadata()
        assert self.rows is not None
        engine, errors = self.engine, self.engine.errors
        for source, target in zip(self.plan.restore_src, self.plan.restore_dst):
            engine.states[target] = engine.states[source].clone()
        for item, (rows, window_rows) in zip(self.inputs, self.rows):
            start, expected = item.start, item.expected
            # Row 0 is padding.
            errors[0] += (rows <= 0).sum() + (
                engine.full_kv[rows[:start]] != expected[:start]
            ).sum()
            if engine.hybrid:
                first = max(0, start - engine.window)
                read = engine.window_kv[window_rows[first:start]]
                errors[1] += (window_rows[first:] <= 0).sum() + (
                    read != expected[first:start]
                ).sum()
            if engine.hybrid and start > 0:
                state = engine.states[engine.request_slot(item.pool_idx)]
                errors[2] += (state != expected[start - 1]).sum()
        for item, (rows, window_rows) in zip(self.inputs, self.rows):
            engine.full_kv[rows[item.start :]] = item.expected[item.start :]
            if engine.hybrid:
                engine.window_kv[window_rows[item.start :]] = item.expected[item.start :]
                engine.states[engine.request_slot(item.pool_idx)] = item.expected[-1]
        computed = torch.cat([item.expected[item.start :] for item in self.inputs])
        for end, target in zip(self.plan.prefill_ends, self.plan.prefill_dst):
            engine.states[target] = computed[end - 1]
        for source, target in zip(self.plan.decode_src, self.plan.decode_dst):
            engine.states[target] = engine.states[source].clone()


class _Engine:
    """The scheduling loop with a simulated model, in a random configuration."""

    def __init__(
        self,
        seed: int,
        device: torch.device,
        monkeypatch: pytest.MonkeyPatch,
        *,
        hybrid: bool,
        host_cache: bool,
        small_window_pool: bool = False,
        small_full_pool: bool = False,
        cache_outputs: bool = True,
    ) -> None:
        self.cache_outputs = cache_outputs
        self.rng = rng = random.Random(seed)
        self.device, self.hybrid = device, hybrid
        self.page_size = page_size = rng.choice([1, 4, 4, 4])
        self.window = rng.choice([5, 13, 16])
        self.max_running = rng.choice([1, 3, 6])
        self.size, self.num_states = rng.choice([256, 512, 1024]), rng.choice([1, 3, 8, 40])
        self.chunk_size = rng.choice([None, None, 16, 32])
        self.overlap = rng.random() < 0.8
        self.offload_retracted = rng.random() < 0.5
        self.new_token_ratio = rng.choice([None, 0.05, 0.7])
        monkeypatch.setattr(state_pool_module, "MAMBA_TRACK_INTERVAL", rng.choice([8, 16]))
        monkeypatch.setattr(cache_module, "LOAD_BACK_THRESHOLD", rng.choice([1, 10]))
        self.size_swa = rng.choice([128, 160, 256])
        if small_window_pool:
            self.max_running, self.chunk_size = 6, rng.choice([16, 32])
            # Little more than the smallest pool that the model runner accepts.
            kept = self.window + sconv_track_interval(page_size)
            self.size_swa = -(-kept // page_size) * page_size + rng.choice([4, 6, 8]) * page_size
        if small_full_pool:
            self.max_running, self.chunk_size = 6, rng.choice([16, 32])
            self.size = MAX_LEN  # Room for one request of the maximum length.

        self.streams: Tuple[torch.cuda.Stream, ...] = ()
        self.other_work = torch.empty(0)
        if device.type == "cuda":
            self.streams = (torch.cuda.current_stream(), torch.cuda.Stream())
            self.other_work = torch.rand(3000, 3000, device=device)
        monkeypatch.setattr(core, "_GLOBAL_CTX", None)
        core.set_global_ctx(core.Context(page_size=page_size))
        page_table = torch.zeros((self.max_running + 1, MAX_LEN), dtype=torch.int32, device=device)
        self.state_pool: SconvStatePool | None = None
        pools: dict[ComponentType, DevicePool] = {}
        if hybrid:
            kv_cache: Any = SWAKVPool(
                size=self.size,
                size_swa=self.size_swa,
                page_size=page_size,
                dtype=torch.float64,
                head_num=1,
                head_dim=1,
                swa_attention_layer_ids=[1],
                full_attention_layer_ids=[0],
                device=device,
            )
            self.allocator: Any = SWATokenToKVPoolAllocator(
                self.size, self.size_swa, page_size, torch.int32, device, kv_cache
            )
            self.state_pool = SconvStatePool(
                1,
                self.max_running,
                4,
                {SconvType.K: 1},
                torch.float64,
                device,
                num_checkpoints=self.num_states,
            )
            pools = {
                ComponentType.FULL: kv_cache.full_kv_pool,
                ComponentType.SWA: kv_cache.swa_kv_pool,
                ComponentType.MAMBA: self.state_pool,
            }
            self.window_kv = kv_cache.k_cache(1).reshape(-1)
            self.states = self.state_pool.state(SconvType.K, 0)
        else:
            num_pages = self.size // page_size + 1
            kv_cache = MHAKVCache(1, 1, 1, num_pages, page_size, torch.float64, device)
            self.allocator = create_token_to_kv_pool_allocator(
                self.size, page_size, device, kv_cache
            )
            pools = {ComponentType.FULL: kv_cache}
        self.full_kv = kv_cache.k_cache(0).reshape(-1)
        self.cache = CacheManager(
            self.size // page_size,
            page_size,
            page_table,
            kv_cache=kv_cache,
            token_to_kv_pool_allocator=self.allocator,
            sliding_window_size=self.window,
            sconv_state_pool=self.state_pool,
        )
        self.controller: _LateController | None = None
        assert self.cache.radix_cache is not None
        if host_cache:
            self.controller = _LateController(self)
            self.cache.radix_cache.init_hicache(
                self.controller,
                pools,
                rng.choice([0.3, 1.0, 2.0, 5.0]),
                rng.choice(["write_through", "write_back", "write_through_selective"]),
            )
        self.table = TableManager(self.max_running, page_table)
        self.decode = DecodeManager()
        self.prefill = PrefillManager(
            self.cache, self.table, self.decode, reserve_decode=True, chunk_budget=self.chunk_size
        )
        self.retraction = RetractionManager(
            kv_cache,
            self.cache,
            self.table,
            self.decode,
            max_cpu_bytes=1 << 30,
            sconv_state_pool=self.state_pool,
        )
        self.processor = SchedulerBatchResultProcessor(
            tokenizer=None,  # type: ignore[arg-type]
            eos_token_ids={EOS},
            cache_manager=self.cache,
            decode_manager=self.decode,
            free_req_resources=self._free_req_resources,
            prefix_insert_limit=self._prefix_insert_limit,
            loop_steps=1,
            prefill_loop_steps=1,
        )
        # The forward launched last.
        self.latest: _Forward | None = None
        self.live: dict[int, Req] = {}
        self.finished: List[Req] = []
        # The tokens on the device, which are ahead of the processed ones.
        self.tokens: dict[int, List[int]] = {}
        self.history = [
            [rng.randrange(4, 9) for _ in range(rng.randrange(1, 70))] for _ in range(3)
        ]
        # Wrong rows of the full KV, the window KV and the states.
        self.errors = torch.zeros(3, dtype=torch.int64, device=device)
        # All decisions that tensor-parallel ranks must take equally.
        self.decisions: List[Tuple[Any, ...]] = []

    def _prefix_insert_limit(self, req: Req) -> int | None:
        return None if self.cache_outputs else req.origin_input_len

    def _free_req_resources(self, req: Req) -> None:
        """As the scheduler: only a request that stopped early can be in a forward in flight."""
        if req.device_len > req.total_len:
            self.wait_for_model()
        self.table.free(req.kv.req_pool_idx)
        self.cache.cache_req(req, finished=True, insert_limit=self._prefix_insert_limit(req))
        req.kv.reset_device_state()

    def request_slot(self, pool_idx: int) -> int:
        assert self.state_pool is not None
        return self.state_pool.request_slot(pool_idx)

    def wait_for_model(self) -> None:
        """Let the scheduler's later work follow all launched forwards."""
        if self.streams:
            self.streams[0].wait_stream(self.streams[1])
        elif self.latest is not None:
            self.latest.run()

    def synchronize(self) -> None:
        for stream in self.streams:
            stream.synchronize()
        if self.controller is not None:
            self.controller.synchronize()

    def _launch(self, batch: ScheduleBatch) -> _Forward:
        batch.maybe_evict_swa(
            self.cache,
            launches_before_result=self.overlap,
            chunked_prefill_size=self.chunk_size or -1,
        )
        self.cache.allocate_paged(
            batch.reqs, num_running_reqs=self.table.allocated_size, is_prefill=batch.is_prefill
        )
        batch.count_batch_idx()
        plan = batch.prepare_sconv_checkpoints(self.cache) or SconvCheckpoints()
        self.decisions.append(
            (batch.is_prefill, [(r.uid, r.kv.kv_committed_len, r.device_len) for r in batch.reqs])
        )
        launched = self.latest = _Forward(self, batch, plan)
        for req, is_middle, token in zip(
            launched.reqs, launched.is_middle_chunks, launched.next_tokens
        ):
            req.complete_one(is_middle_chunk=is_middle)
            if not is_middle:
                req.is_retracted = False
                self.tokens[req.uid][req.device_len - 1 :] = [token]
        self.decode.filter_reqs(batch.reqs)
        return launched

    def _process(self, launched: _Forward | None) -> None:
        if launched is None:
            return
        assert self.latest is not None
        if launched.done_event is not None:
            launched.done_event.synchronize()
        else:
            launched.run()
        if launched.batch.is_prefill:
            # As the scheduler: an insertion can remap rows of the forward in flight.
            if self.latest.metadata_ready is not None:
                self.streams[0].wait_event(self.latest.metadata_ready)
            else:
                self.latest.read_metadata()
        next_tokens = SimpleNamespace(next_tokens_cpu=torch.tensor(launched.next_tokens))
        outputs = self.processor.process_batch_result(launched, next_tokens)  # type: ignore[arg-type]
        for output in outputs:
            if output.finished:
                req = self.live.pop(output.uid)
                self.finished.append(req)
                self.history.append(req.get_token_ids().tolist())

    def _add_request(self, uid: int) -> None:
        """Extend a random beginning of an earlier request."""
        rng, base = self.rng, self.rng.choice(self.history)
        cut = rng.choice([len(base), len(base), rng.randrange(1, len(base) + 1)])
        new = [rng.randrange(4, 9) for _ in range(rng.choice([0, 1, 5, 30]))]
        prompt = (base[:cut] + new)[:100]
        params = SamplingParams(max_new_tokens=rng.randrange(1, 50), temperature=0, top_k=1)
        req = Req(uid, torch.tensor(prompt, dtype=torch.int32), params)
        self.tokens[uid], self.live[uid] = prompt, req
        self.prefill.pending_list.append(req)

    def _abort_random_request(self) -> None:
        uid = self.rng.choice(list(self.live))
        if not self.retraction.abort_req(uid):
            req = self.prefill.abort_req(uid) or self.decode.abort_req(uid)
            if req is None:
                return  # Its last token is in flight.
            req.finished_reason = "abort"
            if req.kv.holds_kv:
                self.wait_for_model()
                self.cache.release_req(req)
                self.table.free(req.kv.req_pool_idx)
                req.kv.reset_device_state()
        del self.live[uid]

    def _schedule(self, in_flight: bool) -> ScheduleBatch | None:
        retracted = self.decode.retract_decode(
            self.cache,
            self.table,
            has_chunked_req=self.prefill.has_chunked_req,
            retraction_backup=(
                self.retraction.retraction_backup if self.offload_retracted else None
            ),
        )
        batch = None
        if retracted:
            self.decisions.append(("retract", [req.uid for req in retracted]))
            if not self.offload_retracted:
                for req in retracted:
                    self.prefill.add_retracted_req(req)
        else:
            if self.retraction.runnable and not self.prefill.has_chunked_req:
                self.wait_for_model()
                self.retraction.resume_retracted_reqs(new_token_ratio=self.new_token_ratio)
            batch = self.prefill.schedule_next_batch(
                64,
                reserved_size=self.cache.new_pages_required(self.decode.running_reqs)
                * self.page_size,
                allow_new_requests=not self.retraction.runnable,
                forward_in_flight=in_flight,
                new_token_ratio=self.new_token_ratio,
            )
        if batch is None and self.decode.runnable:
            reqs = sorted(self.decode.running_reqs, key=lambda req: req.uid)
            batch = ScheduleBatch(reqs, "decode")
        return batch

    def run(self) -> None:
        num_requests, uid, idle_steps = self.rng.randrange(10, 60), 0, 0
        last: _Forward | None = None
        while uid < num_requests or self.live:
            while uid < num_requests and self.rng.random() < 0.3:
                self._add_request(uid)
                uid += 1
            if self.live and self.rng.random() < 0.02:
                self._abort_random_request()
            if not self.cache.check_decode_mem(self.decode.running_reqs):
                self._process(last)
                last = None
            batch = self._schedule(in_flight=last is not None)
            launched = self._launch(batch) if batch is not None else None
            self._process(last)
            idle_steps = 0 if batch is not None or last is not None else idle_steps + 1
            assert idle_steps < 300 or not self.live, "No request can continue."
            last = launched
            if not self.overlap:
                self._process(last)
                last = None
            assert self.cache.radix_cache is not None
            self.cache.radix_cache.check_integrity()
        self._process(last)
        self.synchronize()
        self._check_end()

    def _check_end(self) -> None:
        assert not self.errors.any(), f"Wrong full KV, window KV, states: {self.errors.tolist()}"
        for req in self.finished:
            tokens = req.origin_input_ids.tolist()
            for token in req.output_ids:
                assert token == _next_token(_prefix_hashes(tokens)[-1])
                tokens.append(token)
        # Nothing leaks: without the prefix cache, every row and slot is free again.
        assert self.table.available_size == self.max_running and not self.decode.running_reqs
        self.cache.check_integrity()
        self.cache.clear()
        self.cache.check_integrity()
        if self.state_pool is not None:
            assert len(self.state_pool.free_slots) == self.num_states
            assert self.allocator.full_available_size() == self.size
            assert self.allocator.swa_available_size() == self.size_swa
        else:
            assert self.allocator.available_size() == self.size
        if self.controller is not None:
            assert self.cache.radix_cache is not None
            for component in self.cache.radix_cache.components:
                assert component.host_pool is not None
                assert component.host_pool.available_size == component.host_pool.num_rows


@pytest.mark.parametrize("device", DEVICES, indirect=True)
@pytest.mark.parametrize("host_cache", [False, True], ids=["device", "host"])
@pytest.mark.parametrize("hybrid", [False, True], ids=["full", "hybrid"])
def test_random_requests(
    hybrid: bool, host_cache: bool, device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every request reads its own KV and states, gets the right tokens, and frees its memory."""
    num_loads = 0
    for seed in SEEDS if device.type == "cpu" else CUDA_SEEDS:
        engine = _Engine(seed, device, monkeypatch, hybrid=hybrid, host_cache=host_cache)
        try:
            engine.run()
        except (AssertionError, RuntimeError) as error:
            raise AssertionError(f"Seed {seed} failed: {error}") from error
        finally:
            engine.synchronize()
        num_loads += engine.controller.num_loads if engine.controller is not None else 0
    assert (num_loads > 0) == host_cache


@pytest.mark.parametrize("device", ["cpu"], indirect=True)
@pytest.mark.parametrize("host_cache", [False, True], ids=["device", "host"])
@pytest.mark.parametrize("small_pool", ["window", "full"])
def test_random_requests_in_small_pools(
    small_pool: str, host_cache: bool, device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With room for little more than one request, all requests still finish."""
    small_window = small_pool == "window"
    for seed in SMALL_WINDOW_SEEDS if small_window else SMALL_FULL_SEEDS:
        engine = _Engine(
            seed,
            device,
            monkeypatch,
            hybrid=True,
            host_cache=host_cache,
            small_window_pool=small_window,
            small_full_pool=not small_window,
        )
        try:
            engine.run()
        except (AssertionError, RuntimeError) as error:
            raise AssertionError(f"Seed {seed} failed: {error}") from error


@pytest.mark.parametrize("device", ["cpu"], indirect=True)
def test_random_requests_with_cached_prompts_only(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recomputed request can match a longer prefix than the prompt that it may insert."""
    for seed in PROMPT_CACHE_SEEDS:
        engine = _Engine(
            seed,
            device,
            monkeypatch,
            hybrid=False,
            host_cache=False,
            small_full_pool=True,
            cache_outputs=False,
        )
        try:
            engine.run()
        except (AssertionError, RuntimeError) as error:
            raise AssertionError(f"Seed {seed} failed: {error}") from error


@pytest.mark.parametrize("device", ["cpu"], indirect=True)
@pytest.mark.parametrize("new_token_ratio", [None, 0.7], ids=["greedy", "new_token_ratio"])
def test_prompt_that_fills_the_pool(
    new_token_ratio: float | None, device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt whose chunks do not end at pages can own all pages before its last chunk."""
    engine = _Engine(0, device, monkeypatch, hybrid=False, host_cache=False, small_full_pool=True)
    assert engine.page_size == 4 and engine.size == MAX_LEN
    table = engine.table
    for uid, chunk_size in enumerate((7, 53, 79)):
        prompt = torch.arange(MAX_LEN - 1, dtype=torch.int32) + uid
        req = Req(uid, prompt, SamplingParams(max_new_tokens=1))
        prefill = PrefillManager(engine.cache, table, engine.decode, chunk_budget=chunk_size)
        prefill.pending_list.append(req)
        while prefill.runnable:
            batch = prefill.schedule_next_batch(
                MAX_LEN, forward_in_flight=False, new_token_ratio=new_token_ratio
            )
            assert batch is not None, f"Stuck after {req.kv.kv_committed_len} tokens"
            engine.cache.allocate_paged(batch.reqs, is_prefill=True)
            req.complete_one(is_middle_chunk=req.device_len < req.input_len)
        engine.cache.release_req(req)
        table.free(req.kv.req_pool_idx)
    engine.cache.check_integrity()


@pytest.mark.parametrize("device", ["cpu"], indirect=True)
def test_equal_decisions_on_all_ranks(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The order of a set of requests differs between processes, and must not matter."""
    for seed in SET_ORDER_SEEDS:
        decisions = []
        for sign in (1, -1):
            monkeypatch.setattr(Req, "__hash__", lambda self, sign=sign: sign * (self.uid + 2))
            engine = _Engine(
                seed, device, monkeypatch, hybrid=True, host_cache=True, small_window_pool=True
            )
            engine.run()
            decisions.append(engine.decisions)
        assert decisions[0] == decisions[1], f"Seed {seed}"


def _pools(device: torch.device) -> Iterator[Tuple[DevicePool, List[torch.Tensor], int, int]]:
    """Yield each kind of device pool, its buffers, their number of rows, and the first row that
    the cache may use."""
    kv = MHAKVCache(4, 6, 32, 9, 64, torch.bfloat16, device)
    yield kv, [kv._kv_buffer], 9 * 64, 0
    mxfp8 = MHAKVCacheMXFP8(4, 3, 128, 5, 128, torch.bfloat16, device)
    yield mxfp8, [mxfp8._kv_buffer, mxfp8._scale_buffer], 5 * 128, 0
    shapes = {GDPStateType.SSM: (2, 5), GDPStateType.CONV: (7,)}
    dtypes = {GDPStateType.SSM: torch.float32, GDPStateType.CONV: torch.bfloat16}
    states = RecurrentStatePool(3, 4, shapes, dtypes, device, num_checkpoints=9)
    yield states, list(states._states.values()), states.num_slots, 5


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_host_copies_are_exact(device: torch.device) -> None:
    """A backup and a load restore every byte, also from split host rows."""

    def content(buffers: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat([buffer.reshape(-1).view(torch.uint8) for buffer in buffers]).clone()

    streams = (torch.cuda.current_stream(),) if device.type == "cuda" else ()
    controller = HiCacheController(device, streams)
    for pool, buffers, total_rows, first_row in _pools(device):
        # A host row holds all bytes of a device row.
        assert pool.host_row_bytes * total_rows == sum(buffer.nbytes for buffer in buffers)
        for buffer in buffers:
            buffer.view(torch.uint8).random_(0, 100)
        before = content(buffers)
        num_rows = 6 if first_row > 0 else pool.num_host_rows // 2
        rows = first_row + torch.randperm(num_rows, device=device)
        host = HostPool(pool, 2 * num_rows, pin_memory=device.type == "cuda")
        gap = host.alloc(3)
        tail = host.alloc(num_rows - 3)
        assert gap is not None and tail is not None
        host.free(gap)
        head = host.alloc(3)
        assert head is not None
        transfer = PoolTransfer(host, rows, HostRows(tail.runs + head.runs))
        controller.wait_backup(controller.backup([transfer]))
        saved = pool.read_host_rows(rows).clone()
        pool.write_host_rows(rows, torch.zeros_like(saved))
        assert not torch.equal(content(buffers), before)
        controller.load([transfer])
        assert torch.equal(content(buffers), before)
        moved = rows.roll(1)
        controller.load([PoolTransfer(host, moved, transfer.host_rows)])
        assert torch.equal(pool.read_host_rows(moved), saved)
