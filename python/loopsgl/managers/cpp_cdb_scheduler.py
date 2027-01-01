from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch

from loopsgl.attention.fa import FlashAttentionBackend
from loopsgl.core import Req
from loopsgl.distributed import get_tp_info
from loopsgl.env import ENV
from loopsgl.managers.cdb_scheduler import CDBDecodeToken, CDBScheduler
from loopsgl.managers.io_struct import AbortReq, BaseReq
from loopsgl.managers.scheduler_components.config import SchedulerConfig
from loopsgl.model_executor.cdb_model_runner import GateOutput
from loopsgl.model_executor.loop_scheduler import LoopResult, LoopScheduler, LoopToken, Turn
from loopsgl.utils import div_ceil

POLL_INTERVAL = 20e-6


class CppCDBScheduler(CDBScheduler):
    """Run the loop steps on a C++ thread.

    The C++ thread forms the same batches in the same order as CDBScheduler. It owns all decode
    tokens and the free KV pages from _run_core() until _stop_loop(). Python processes the results
    of each coda while the next core step runs, and takes turns between a coda and a core step to
    run prefills.
    """

    def __init__(self, config: SchedulerConfig) -> None:
        super().__init__(config)
        runner = self.model_runner
        if (
            not self.refill
            or get_tp_info().size != 1
            or not isinstance(runner.attn_backend, FlashAttentionBackend)
            or runner.graph_runner.max_graph_bs < config.max_running_req
            or runner.model.model.loop_params.exit_threshold is None
            or config.model_config.supports_request_loops
            or config.enable_hierarchical_cache
            or config.enable_cuda_event_timing
            or runner.page_table.shape[1] % config.page_size
            or self.cache_manager.swa_allocator is not None
            or ENV.DISABLE_OVERLAP_SCHEDULING
        ):
            raise ValueError(
                "The C++ scheduler requires refill, one GPU, the fa attention backend, CUDA graphs "
                "up to the maximum number of running requests, an exit threshold, no per-request "
                "loop counts, no hierarchical host cache, no CUDA event timing, a page size that "
                "divides the length of the page table, no hybrid SWA memory, and overlap scheduling."
            )
        self.loop = LoopScheduler(
            runner,
            self.token_pool,
            config.page_size,
            self.min_coda_batch_size,
            lookahead=not self.disable_lookahead_exit,
        )
        self.loop_active = False
        self.loop_reqs: dict[int, Req] = {}
        # By request ID. The C++ thread can read those of an ended request until it stops.
        self.replay_depths: dict[int, np.ndarray] = {}
        # Whether the requests of the last coda already account for its tokens.
        self.coda_completed = False
        self.kv_freed = False
        self.admission_changed = True

    def _event_loop_iteration(self) -> None:
        if self.loop_active:
            self._serve_loop()
            return
        super()._event_loop_iteration()
        if self.loop_active:
            self._ack()

    @staticmethod
    def _supports(req: Req) -> bool:
        params = req.sampling_params
        return not (
            req.return_logprob
            or params.trace_decode_token_ids is not None
            or (params.sampling_seed is not None and not params.is_greedy)
        )

    def _run_core(self, tokens: Sequence[CDBDecodeToken]) -> None:
        """Hand all decode tokens to the C++ thread, which starts with this step."""
        if (
            self.draining_for_memory
            or self.recovery_deferred
            or not all(
                self._supports(token.req)
                for token in self.core_ready_tokens + self.coda_ready_tokens
            )
        ):
            super()._run_core(tokens)
            return
        self._stage_cache = None
        self.loop_active = True
        self.admission_changed = True
        self._lend_pages()
        loop_tokens = self._take_ready_tokens()
        self.model_runner.stream.wait_stream(self.stream)
        self.loop.start(loop_tokens)

    def _take_ready_tokens(self) -> list[LoopToken]:
        exits = set()
        if self.pending_gate is not None:
            pending, self.pending_gate = self.pending_gate, None
            exits = {token for token, exits in zip(pending[0], self._read_gate(pending)) if exits}
        tokens = [self._loop_token(token, token in exits) for token in self.core_ready_tokens]
        tokens += [self._loop_token(token, True, in_coda=True) for token in self.coda_ready_tokens]
        reqs = [token.req for token in self.core_ready_tokens + self.coda_ready_tokens]
        self.loop_reqs.update((req.uid, req) for req in reqs)
        if sampled := [req for req in reqs if not req.sampling_params.is_greedy]:
            self.loop.set_filters(sampled)
        self.core_ready_tokens, self.coda_ready_tokens = [], []
        return tokens

    def _loop_token(
        self, token: CDBDecodeToken, exit_requested: bool, *, in_coda: bool = False
    ) -> LoopToken:
        req, params = token.req, token.req.sampling_params
        replay_depth = 0
        if params.replay_exit_depths is not None:
            if req.uid not in self.replay_depths:
                self.replay_depths[req.uid] = np.array(params.replay_exit_depths, dtype=np.uint8)
            output_index = token.position - req.origin_input_len
            replay_depth = self.replay_depths[req.uid].ctypes.data + output_index
        return LoopToken(
            uid=req.uid,
            row=token.req_pool_idx,
            seq_len=req.device_len,
            depth=token.depth,
            remaining=req.remain_len,
            capacity=req.kv.kv_allocated_len,
            replay_depth=replay_depth,
            exit_requested=exit_requested,
            in_coda=in_coda,
            samples=not params.is_greedy,
        )

    def _serve_loop(self) -> None:
        """Process messages and results while the C++ thread runs."""
        self.ingest_requests()
        if not self.loop_active:
            return
        turn = self.loop.turn
        if turn == Turn.ADMIT:
            self._admit()
        elif turn == Turn.PAGES:
            self._refill_pages()
        elif results := self.loop.poll():
            self._process_loop_results(results)
            self._ack()
        elif not self.loop.running:
            self._stop_loop()
        else:
            time.sleep(POLL_INTERVAL)

    def _ack(self) -> None:
        """Let the C++ thread plan its next stage, and request a turn if a prefill may follow."""
        if self.kv_freed:
            # The next coda takes KV versions from the same stack that these requests returned to.
            self.model_runner.stream.wait_stream(self.stream)
            self.kv_freed = False
        self._request_admission()
        self.loop.ack()

    def _request_admission(self) -> None:
        if self._can_admit():
            self.loop.request_turn()

    def _can_admit(self) -> bool:
        pending = self.prefill_manager.pending_list
        return self.admission_changed and (
            bool(pending and pending[0].kv.holds_kv)
            or (
                (self.prefill_manager.runnable or self.retraction_manager.runnable)
                and self.table_manager.available_size >= (self.config.min_free_slots_delay or 1)
            )
        )

    def _admit(self) -> None:
        """Run all prefills that fit between a coda and the next core step."""
        self._return_pages()
        unpublished = self.loop.unpublished()
        self._complete_reqs(unpublished)
        self.coda_completed = bool(unpublished)
        self.admission_changed = False
        # Order the changes to KV and page table after the last coda.
        self.stream.wait_stream(self.model_runner.stream)
        while not self.draining_for_memory and (batch := self._schedule_prefill()) is not None:
            previous, self.pending_result = self.pending_result, None
            self._run_prefill(batch)
            self.loop.publish()
            if results := self.loop.poll():
                self._process_loop_results(results)
                self.loop.ack()
            self.process_batch_result(previous)
        self.admission_changed = False
        if self.draining_for_memory or not all(
            self._supports(token.req) for token in self.core_ready_tokens
        ):
            self._stop_loop()
            return
        self._lend_pages()
        tokens = self._take_ready_tokens()
        self.model_runner.stream.wait_stream(self.stream)
        self.loop.add(tokens)
        self.loop.end_turn()
        previous, self.pending_result = self.pending_result, None
        self.process_batch_result(previous)
        self._ack()

    def _lend_pages(self) -> None:
        """Lend all free pages to the C++ thread."""
        cache = self.cache_manager
        pages = cache.token_to_kv_pool_allocator.free_pages
        num_pages = len(pages)
        if (pool := cache.version_pool) is not None:
            num_pages = min(num_pages, pool.available_slots // pool.slots_per_token)
        self.loop.lend(pages[:num_pages] * cache.page_size)

    def _return_pages(self) -> None:
        """Take back the pages that the C++ thread has not used."""
        used = self.loop.return_pages()
        allocator = self.cache_manager.token_to_kv_pool_allocator
        allocator.free_pages = allocator.free_pages[used:]
        if (pool := self.cache_manager.version_pool) is not None:
            pool.available_slots -= used * pool.slots_per_token

    def _refill_pages(self) -> None:
        """Evict cached prefixes, or take over if the next coda still lacks pages."""
        cache, pool = self.cache_manager, self.cache_manager.version_pool
        self._return_pages()
        needed, released = self.loop.needed_pages(), 0
        if pool is not None:
            # The coda releases the unused KV versions of its tokens before it reserves new ones.
            depths = [token.depth for token in self.loop.tokens() if token.in_coda]
            released = sum(pool.loop_steps - depth for depth in depths) * pool.core_groups
            pool.available_slots += released
        fits = needed * cache.page_size <= cache.available_size
        if fits:
            self.stream.wait_stream(self.model_runner.stream)
            cache.make_available(needed)
            self._lend_pages()
        if pool is not None:
            pool.available_slots -= released  # Counted again once the coda has completed.
        if not fits:
            self._stop_loop()
            return
        self.model_runner.stream.wait_stream(self.stream)
        self.loop.end_turn()
        self._ack()

    def _stop_loop(self) -> None:
        """Pause the C++ thread and take the decode tokens back."""
        self.loop.pause()
        while results := self.loop.poll():
            self._process_loop_results(results)
        self._return_pages()
        core_tokens, gate = [], []
        for token in self.loop.tokens():
            req = self.loop_reqs.get(token.uid)
            if req is None:
                continue  # It ended after its successor had started.
            decode_token = CDBDecodeToken(req, token.row, token.seq_len - 1, token.depth)
            if token.in_coda:
                self.coda_ready_tokens.append(decode_token)
                continue
            core_tokens.append(decode_token)
            if token.depth:
                gate.append((decode_token, bool(token.exit_requested)))
        # A turn may have added newer tokens.
        self.core_ready_tokens = core_tokens + self.core_ready_tokens
        if gate and not self.disable_lookahead_exit:
            tokens, exits = zip(*gate)
            output = GateOutput(torch.tensor(exits), torch.cuda.Event(), lambda: None)
            self.pending_gate = list(tokens), output
        self.loop_active, self.loop_reqs = False, {}
        self.replay_depths.clear()
        assert all(token.is_live for token in self.core_ready_tokens + self.coda_ready_tokens)

    def _complete_reqs(self, tokens: Sequence[LoopToken | LoopResult]) -> None:
        """Account for the tokens of a coda, their unused KV versions, and the KV of successors."""
        if tokens:
            ratio_before = self.new_token_ratio
            self.new_token_ratio_tracker.decay_step()
            if (
                self.new_token_ratio != ratio_before
                or self.cache_manager.page_size > 1
                or any(
                    req.sampling_params.ignore_eos
                    for req in (
                        *self.prefill_manager.pending_list,
                        *self.retraction_manager.retracted_queue,
                    )
                )
            ):
                self.admission_changed = True
        page_size, pool = self.cache_manager.page_size, self.cache_manager.version_pool
        reqs = [self.loop_reqs[token.uid] for token in tokens]
        for req, token in zip(reqs, tokens):
            if pool is not None and (unused := pool.loop_steps - token.depth):
                req.kv.reclaimed_versions += unused
                pool.available_slots += unused * pool.core_groups
            req.complete_one(is_middle_chunk=False)
            if req.can_decode:
                allocated_len = div_ceil(req.device_len, page_size) * page_size
                req.kv.kv_allocated_len = max(req.kv.kv_allocated_len, allocated_len)
        self.decode_manager.filter_reqs(reqs)

    def _process_loop_results(self, results: list[LoopResult]) -> None:
        if not self.coda_completed:
            self._complete_reqs(results)
        self.coda_completed = False
        reqs = [self.loop_reqs[result.uid] for result in results]
        reply = self.batch_result_processor.process_batch_result(
            SimpleNamespace(
                batch=SimpleNamespace(is_prefill=False),
                reqs=reqs,
                is_middle_chunks=[False] * len(reqs),
            ),
            SimpleNamespace(
                next_tokens_cpu=torch.tensor([result.next_token for result in results])
            ),
            tuple(result.depth for result in results),
        )
        self.send_result(reply)
        self.metrics_reporter.report_decode_stats(
            len(reqs), can_run_cuda_graph=True, num_generated_tokens=len(reply), phase="coda"
        )

    def is_fully_idle(self) -> bool:
        return not self.loop_active and super().is_fully_idle()

    def _process_one_msg(self, msg: BaseReq) -> None:
        if isinstance(msg, AbortReq) and self.loop_active:
            self._stop_loop()
        super()._process_one_msg(msg)
        self.admission_changed = True
        if self.loop_active:
            self._request_admission()

    def _free_req_resources(self, req: Req) -> None:
        self.kv_freed = True
        self.admission_changed = True
        if self.loop_active:
            self.loop.drop(req.uid)
            self.loop_reqs.pop(req.uid, None)
        super()._free_req_resources(req)

    def shutdown(self) -> None:
        self.loop.shutdown()
        self.loop_active = False
        super().shutdown()
