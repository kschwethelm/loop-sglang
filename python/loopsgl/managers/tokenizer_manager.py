from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable

import torch

from loopsgl.managers.io_struct import (
    AbortReq,
    BaseReq,
    BatchStrOutput,
    BatchTokenizedGenerateReqInput,
    FreezeGCReq,
    GenerateReqInput,
    LogprobOutput,
    RequestOutputStats,
    SchedulerControlOutput,
    SchedulerControlReq,
    ScoredStrOutput,
    StrOutput,
    TokenizedGenerateReqInput,
)
from loopsgl.managers.utils import (
    get_context_length_sentence,
    get_input_length_error,
    get_request_length_limits,
    truncate_input_ids,
)
from loopsgl.utils import ZmqAsyncPullQueue, ZmqAsyncPushQueue, init_logger
from loopsgl.utils.gc_utils import freeze_gc
from loopsgl.utils.hf_transformers import get_tokenizer

if TYPE_CHECKING:
    from fastapi import BackgroundTasks, Request
    from transformers import PreTrainedTokenizerBase

    from loopsgl.core import SamplingParams
    from loopsgl.server_args import ServerArgs


logger = init_logger(__name__)
_REQUEST_STATE_WAIT_TIMEOUT = 4.0


# Adapted from SGLang v1.0.1: convert_logprob_style, detokenize_logprob_tokens and
# detokenize_top_logprobs_tokens in python/sglang/srt/managers/tokenizer_manager.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
def format_logprobs(
    scores: LogprobOutput, top_logprobs_num: int, tokenizer: PreTrainedTokenizerBase | None = None
) -> dict[str, list]:
    """Return scores under SGLang's meta_info names as (logprob, token_id, token_text) triples.

    The token text is None without a tokenizer.
    """

    def triples(values: list[float | None], token_ids: list[int]) -> list[tuple]:
        # Each ID is its own sequence, since a flat list decodes to one string.
        texts = (
            tokenizer.batch_decode([[token_id] for token_id in token_ids])
            if tokenizer is not None and token_ids
            else [None] * len(token_ids)
        )
        return list(zip(values, token_ids, texts, strict=True))

    result: dict[str, list] = {}
    for prefix in ("input", "output"):
        values = getattr(scores, f"{prefix}_token_logprobs_val") or []
        token_ids = getattr(scores, f"{prefix}_token_logprobs_idx") or []
        result[f"{prefix}_token_logprobs"] = triples(values, token_ids)
        if top_logprobs_num:
            rows = zip(
                getattr(scores, f"{prefix}_top_logprobs_val") or [],
                getattr(scores, f"{prefix}_top_logprobs_idx") or [],
                strict=True,
            )
            result[f"{prefix}_top_logprobs"] = [
                triples(row, ids) if row is not None else None for row, ids in rows
            ]
    return result


def extend_logprobs(
    total: dict[str, list],
    reply: StrOutput,
    top_logprobs_num: int,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> dict[str, list]:
    """Append a reply's formatted scores to those of the earlier replies."""
    # An abort carries no scores.
    scores = reply.logprobs if isinstance(reply, ScoredStrOutput) else LogprobOutput()
    for name, rows in format_logprobs(scores, top_logprobs_num, tokenizer).items():
        total.setdefault(name, []).extend(rows)
    return total


@dataclass
class ReqState(LogprobOutput):
    """Track responses and wake the frontend waiting for one request."""

    out_list: list[StrOutput] = field(default_factory=list)
    event: asyncio.Event = field(default_factory=asyncio.Event)
    error: Exception | None = None
    prompt_tokens: int = 0
    return_logprob: bool = False
    top_logprobs_num: int = 0
    logprob_start_len: int = -1
    input_ids: tuple[int, ...] = ()
    input_logprobs_received: bool = False
    score_completion_tokens: int = 0
    # Latest received; see RequestOutputStats.
    request_stats: RequestOutputStats = field(default_factory=RequestOutputStats)

    def build_meta_info(self, rid: str, reply: StrOutput) -> dict[str, Any]:
        """Report a reply's token counts and finish reason under SGLang's meta_info names."""
        return {
            "id": rid,
            "finish_reason": reply.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "num_retractions": self.request_stats.retraction_count,
            "reasoning_tokens": reply.reasoning_tokens,
            "completion_tokens": reply.completion_tokens,
            "cached_tokens": self.request_stats.cached_tokens,
            "cached_tokens_details": self.request_stats.cached_tokens_details,
        }

    def append_logprobs(self, reply: ScoredStrOutput) -> None:
        scores = reply.logprobs
        if scores.input_token_logprobs_val is not None:
            if self.input_logprobs_received:
                raise ValueError("Input logprobs were returned twice.")
            self.input_logprobs_received = True
            if scores.input_token_logprobs_idx != list(self.input_ids[self.logprob_start_len :]):
                raise ValueError("Input logprob token positions do not match the request.")
        if scores.output_token_logprobs_val is not None:
            if (
                len(scores.output_token_logprobs_val) != 1
                or reply.completion_tokens != self.score_completion_tokens + 1
            ):
                raise ValueError("Output logprob positions must be consecutive.")
            self.score_completion_tokens = reply.completion_tokens
        for prefix in ("input_token", "output_token", "input_top", "output_top"):
            val_name, idx_name = f"{prefix}_logprobs_val", f"{prefix}_logprobs_idx"
            values, indices = getattr(scores, val_name), getattr(scores, idx_name)
            if values is None:
                if indices is not None:
                    raise ValueError("Logprob values and token IDs must be paired.")
                continue
            if indices is None or len(values) != len(indices):
                raise ValueError("Logprob values and token IDs must have equal lengths.")
            current = getattr(self, val_name)
            if current is None:
                setattr(self, val_name, [])
                setattr(self, idx_name, [])
            getattr(self, val_name).extend(values)
            getattr(self, idx_name).extend(indices)

    def logprob_meta_info(self, completion_tokens: int) -> dict[str, Any]:
        """Check that the scores received so far are complete, and format them."""
        if self.score_completion_tokens != completion_tokens:
            raise ValueError("Completed request has missing output logprobs.")
        if 0 <= self.logprob_start_len < self.prompt_tokens and not self.input_logprobs_received:
            raise ValueError("Completed request has missing input logprobs.")
        result = format_logprobs(self, self.top_logprobs_num)
        if self.top_logprobs_num:
            for prefix in ("input", "output"):
                rows = result[f"{prefix}_top_logprobs"]
                if len(rows) != len(result[f"{prefix}_token_logprobs"]):
                    raise ValueError("Missing top-logprob positions.")
                if any(row is not None and len(row) != self.top_logprobs_num for row in rows):
                    raise ValueError("Incomplete top-logprob response.")
        return result


class TokenizerManager:
    """Tokenize frontend requests, dispatch them, and route worker replies to callers."""

    def __init__(self, server_args: ServerArgs) -> None:
        self.server_args = server_args
        self.tokenizer = get_tokenizer(server_args.model_path)
        self.set_max_req_len(server_args.max_seq_len)
        self.max_loop_depth = server_args.model_config.loop_params.loop_steps or 1
        self.min_exit_depth = 1 if server_args.cdb_config.disable_lookahead_exit else 2
        self.send_to_scheduler = ZmqAsyncPushQueue(
            server_args.zmq_backend_addr, create=False, encoder=BaseReq.encoder
        )
        self.recv_from_detokenizer = ZmqAsyncPullQueue(
            server_args.zmq_frontend_addr, create=True, decoder=BaseReq.decoder
        )
        self.rid_to_state: dict[int, ReqState] = {}
        self._abort_tasks: set[asyncio.Task] = set()
        self.control_futures: dict[int, asyncio.Future[SchedulerControlOutput]] = {}
        self.uid_counter = 0
        self.handle_task: asyncio.Task | None = None
        self.watchdog_task: asyncio.Task | None = None
        self.check_workers: Callable[[], None] | None = None
        self.closed = False
        self.failure: Exception | None = None

    def set_max_req_len(self, max_req_len: int) -> None:
        """Set the prompt-plus-output cap and the longest prompt, as SGLang's get_request_length_limits."""
        self.max_req_len, self.max_req_input_len = get_request_length_limits(max_req_len)

    def new_request(self) -> int:
        """Allocate response state before a request can reach a worker."""
        self._raise_if_unavailable()
        uid = self.uid_counter
        self.uid_counter += 1
        self.rid_to_state[uid] = ReqState()
        return uid

    def _raise_if_unavailable(self) -> None:
        if self.closed:
            raise RuntimeError("The inference engine is shut down.")
        if self.failure is not None:
            raise RuntimeError("An inference worker failed.") from self.failure
        if self.check_workers is not None:
            self.check_workers()

    def auto_create_handle_loop(self) -> None:
        """Start response dispatch and worker monitoring on the caller's event loop."""
        self._raise_if_unavailable()
        if (
            self.handle_task is not None
            and self.handle_task.get_loop() is not asyncio.get_running_loop()
        ):
            raise RuntimeError("Use a single event loop for each inference engine.")
        if self.handle_task is None:
            self.handle_task = asyncio.create_task(self.handle_loop())
            self.watchdog_task = asyncio.create_task(self._watch_workers())

    def _fail_requests(self, error: Exception) -> None:
        self.failure = error
        for state in self.rid_to_state.values():
            state.error = error
            state.event.set()
        for future in self.control_futures.values():
            if not future.done():
                future.set_exception(error)

    async def _watch_workers(self) -> None:
        try:
            while True:
                await asyncio.sleep(0.5)
                self._raise_if_unavailable()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail_requests(exc)

    async def handle_loop(self) -> None:
        """Dispatch generation and control replies without losing concurrent requests."""
        try:
            while True:
                message = await self.recv_from_detokenizer.get()
                messages = message.data if isinstance(message, BatchStrOutput) else [message]
                for reply in messages:
                    if isinstance(reply, SchedulerControlOutput):
                        future = self.control_futures.get(reply.uid)
                        if future is not None and not future.done():
                            future.set_result(reply)
                    elif isinstance(reply, StrOutput):
                        state = self.rid_to_state.get(reply.uid)
                        if state is not None:
                            state.out_list.append(reply)
                            state.event.set()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail_requests(exc)

    async def _tokenize_one_request(self, obj: GenerateReqInput) -> TokenizedGenerateReqInput:
        """Prepare supplied token IDs or tokenize text before scheduler dispatch."""
        if (obj.text is None) == (obj.input_ids is None):
            raise ValueError("Specify exactly one of text and input_ids.")
        token_ids = obj.input_ids
        if token_ids is None:
            token_ids = self.tokenizer.encode(obj.text)
        trace = obj.sampling_params.trace_decode_token_ids
        if trace is not None:
            if not isinstance(trace, list):
                raise ValueError("trace_decode_token_ids must be a list of token IDs.")
            obj.sampling_params = replace(obj.sampling_params, trace_decode_token_ids=trace.copy())
        if obj.return_logprob or obj.sampling_params.trace_decode_token_ids is not None:
            if any(isinstance(t, bool) or not isinstance(t, int) for t in token_ids):
                raise ValueError("Input token IDs must be integers.")
        input_ids = torch.tensor(token_ids, dtype=torch.int32, device="cpu")
        input_ids = self._validate_one_request(obj, input_ids)
        state = self.rid_to_state.get(obj.uid)
        if state is not None:
            state.prompt_tokens = len(input_ids)
            state.return_logprob = obj.return_logprob
            state.top_logprobs_num = obj.top_logprobs_num
            state.logprob_start_len = obj.logprob_start_len
            if obj.return_logprob and 0 <= obj.logprob_start_len < len(input_ids):
                state.input_ids = tuple(input_ids.tolist())
        return TokenizedGenerateReqInput(
            uid=obj.uid,
            input_ids=input_ids,
            sampling_params=obj.sampling_params,
            return_logprob=obj.return_logprob,
            logprob_start_len=obj.logprob_start_len,
            top_logprobs_num=obj.top_logprobs_num,
            # Adapted from SGLang main (commit 833eee7): _draw_filler_seeds in
            # python/sglang/srt/managers/scheduler_components/request_receiver.py.
            # Global context: scheduler ranks receive the raw request bytes, so the filler seed is
            # drawn here, once for every rank. The seeded samplers hash each seed as uint64; any
            # int64 works.
            filler_seed=secrets.randbits(63),
            require_reasoning=obj.require_reasoning,
        )

    def _validate_one_request(self, obj: GenerateReqInput, input_ids: torch.Tensor) -> torch.Tensor:
        """Validate input lengths, sampling parameters, and exit depths before admission.

        Returns the input IDs, head-truncated with --allow-auto-truncate.
        """
        params = obj.sampling_params
        params.normalize()
        params.verify()
        if len(input_ids) == 0:
            raise ValueError("Prompts and generation budgets must be nonempty.")
        allow_auto_truncate = self.server_args.allow_auto_truncate
        error_msg = get_input_length_error(len(input_ids), self.max_req_input_len)
        if error_msg is not None:
            if not allow_auto_truncate:
                raise ValueError(error_msg)
            logger.warning(
                f"The input ({len(input_ids)} tokens) is longer than the maximum "
                f"allowed length ({self.max_req_input_len} tokens on this "
                "server). Truncating the input."
            )
            input_ids = truncate_input_ids(input_ids, max_len=self.max_req_input_len)

        # Scoring, forced decoding and exit replay need their exact output budget,
        # so --allow-auto-truncate never lowers it.
        scores_input = obj.return_logprob and 0 <= obj.logprob_start_len < len(input_ids)
        exact_budget = (
            scores_input
            or params.trace_decode_token_ids is not None
            or params.replay_exit_depths is not None
        )
        input_token_num = len(input_ids)
        max_new_tokens = params.max_new_tokens
        context_max_new_tokens = self.max_req_len - input_token_num
        if max_new_tokens is not None and max_new_tokens > context_max_new_tokens:
            if allow_auto_truncate and not exact_budget:
                logger.warning(
                    f"Requested token count ({input_token_num} input + {max_new_tokens} new) "
                    f"exceeds the model's maximum context length ({self.max_req_len} tokens "
                    "on this server). Truncating max_new_tokens."
                )
                params.max_new_tokens = max(0, context_max_new_tokens)
            else:
                total_tokens = max_new_tokens + input_token_num
                error_msg = (
                    "Requested token count exceeds the model's maximum context length. "
                    f"{get_context_length_sentence(self.max_req_len)} "
                    f"You requested a total of {total_tokens} "
                    f"tokens: {input_token_num} tokens from the input messages and "
                    f"{max_new_tokens} tokens for the completion. Please reduce the number "
                    f"of tokens in the input messages or the completion to fit within the limit."
                )
                raise ValueError(error_msg)

        vocab_size = self.server_args.model_config.vocab_size
        if input_ids.min().item() < 0 or input_ids.max().item() >= vocab_size:
            raise ValueError("Input token ID is outside the model vocabulary.")
        if not isinstance(obj.return_logprob, bool):
            raise ValueError("return_logprob must be a boolean.")
        if not isinstance(obj.require_reasoning, bool):
            raise ValueError("require_reasoning must be a boolean.")
        if (
            isinstance(obj.logprob_start_len, bool)
            or not isinstance(obj.logprob_start_len, int)
            or not -1 <= obj.logprob_start_len <= len(input_ids)
        ):
            raise ValueError("logprob_start_len must be between -1 and the input length.")
        if (
            isinstance(obj.top_logprobs_num, bool)
            or not isinstance(obj.top_logprobs_num, int)
            or not 0 <= obj.top_logprobs_num <= vocab_size
        ):
            raise ValueError("top_logprobs_num must be between zero and the vocabulary size.")
        if not obj.return_logprob and (obj.logprob_start_len != -1 or obj.top_logprobs_num):
            raise ValueError("Input/top logprobs require return_logprob=True.")
        # The scores of output tokens alone need no special configuration.
        if scores_input or params.trace_decode_token_ids is not None:
            config = self.server_args
            if (
                not config.disable_radix_cache
                or config.retraction_mode != "none"
                or config.chunked_prefill_size > 0
            ):
                raise ValueError(
                    "Input logprobs/forced decoding require disable_radix_cache=True, retraction_mode='none', and chunked_prefill_size=-1."
                )
            if scores_input and (
                config.loop_cache_policy == "shared"
                or config.loop_params.exit_threshold is not None
            ):
                raise ValueError(
                    "Shared-KV and early-exit scoring require output logprobs with forced decoding."
                )
        if params.max_new_tokens == 0 and (
            obj.return_logprob or params.trace_decode_token_ids is not None
        ):
            raise ValueError("Logprobs/forced decoding require max_new_tokens of at least 1.")
        if (num_loops := params.num_loops) is not None:
            if not self.server_args.model_config.supports_request_loops:
                raise ValueError("This model does not support num_loops.")
            if (
                isinstance(num_loops, bool)
                or not isinstance(num_loops, int)
                or not 1 <= num_loops <= self.max_loop_depth
            ):
                raise ValueError(
                    f"num_loops must be an integer between 1 and {self.max_loop_depth}, "
                    "the server's loop count."
                )
        elif self.server_args.model_config.supports_request_loops:
            params.num_loops = self.max_loop_depth
        depths = params.replay_exit_depths
        if depths is not None:
            if params.max_new_tokens is None:
                raise ValueError("Recorded exit replay requires max_new_tokens.")
            if len(depths) != params.max_new_tokens - 1 or any(
                isinstance(depth, bool)
                or not isinstance(depth, int)
                or not self.min_exit_depth <= depth <= self.max_loop_depth
                for depth in depths
            ):
                raise ValueError(
                    "Recorded exit depths must match the output budget and configured depth bounds."
                )
        return input_ids

    async def _send_one_request(self, obj: TokenizedGenerateReqInput) -> None:
        """Send a prepared generation request directly to the scheduler."""
        await self.send_to_scheduler.put(obj)

    async def send_request(self, obj: GenerateReqInput) -> None:
        """Prepare and submit one HTTP request with response state already allocated."""
        self.auto_create_handle_loop()
        dispatch_started = False
        try:
            tokenized_obj = await self._tokenize_one_request(obj)
            dispatch_started = True
            await self._send_one_request(tokenized_obj)
        except BaseException:
            self.rid_to_state.pop(obj.uid, None)
            if dispatch_started and not self.closed:
                await asyncio.gather(self.abort_request(obj.uid), return_exceptions=True)
            raise

    async def _wait_one_response(
        self, uid: int, request: Request | None = None
    ) -> AsyncIterator[StrOutput]:
        """Yield replies and abort HTTP work when its waiting client disconnects."""
        state = self.rid_to_state[uid]
        try:
            while True:
                if request is None:
                    await state.event.wait()
                else:
                    try:
                        await asyncio.wait_for(
                            state.event.wait(), timeout=_REQUEST_STATE_WAIT_TIMEOUT
                        )
                    except asyncio.TimeoutError:
                        pass
                state.event.clear()
                if state.error is not None:
                    message = (
                        "The inference engine is shut down."
                        if self.closed
                        else "An inference worker failed."
                    )
                    raise RuntimeError(message) from state.error
                if request is not None and await request.is_disconnected():
                    raise ValueError(f"Client disconnected. Abort request {uid}.")
                pending, state.out_list = state.out_list, []
                for reply in pending:
                    if reply.error is not None:
                        raise ValueError(reply.error)
                    if reply.request_stats is not None:
                        state.request_stats = reply.request_stats
                    if reply.finished:
                        self.rid_to_state.pop(uid, None)
                    yield reply
                    if reply.finished:
                        return
        except Exception:
            if uid in self.rid_to_state and not self.closed:
                await self._abort_quietly(uid)
            raise
        except BaseException:
            if uid in self.rid_to_state and not self.closed:
                # A cancelled or closed waiter cannot rely on awaiting the abort, since a
                # cancelled response task is cancelled again at each await, so the abort runs as
                # its own task.
                task = asyncio.get_running_loop().create_task(self._abort_quietly(uid))
                self._abort_tasks.add(task)
                task.add_done_callback(self._abort_tasks.discard)
            raise
        finally:
            self.rid_to_state.pop(uid, None)

    # Adapted from SGLang main (commit 833eee7): python/sglang/srt/managers/tokenizer_manager.py.
    # Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
    def create_abort_task(self, obj: GenerateReqInput | list[GenerateReqInput]) -> BackgroundTasks:
        from fastapi import BackgroundTasks

        # Abort the request if the client is disconnected.
        async def abort_request() -> None:
            await asyncio.sleep(2)
            for request in obj if isinstance(obj, list) else [obj]:
                if request.uid in self.rid_to_state and not self.closed:
                    await self._abort_quietly(request.uid)

        background_tasks = BackgroundTasks()
        background_tasks.add_task(abort_request)
        return background_tasks

    async def _send_batch_request(self, requests: list[TokenizedGenerateReqInput]) -> None:
        """Send prepared requests together to preserve offline batch admission."""
        await self.send_to_scheduler.put(BatchTokenizedGenerateReqInput(batch=requests))

    async def _handle_batch_request(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: list[SamplingParams],
        *,
        return_logprob: bool,
        logprob_start_len: int,
        top_logprobs_num: int,
        require_reasoning: bool,
    ) -> list[dict[str, Any]]:
        uids = [self.new_request() for _ in prompts]
        requests = [
            GenerateReqInput(
                uid=uid,
                text=prompt if isinstance(prompt, str) else None,
                input_ids=None if isinstance(prompt, str) else prompt,
                sampling_params=params,
                return_logprob=return_logprob,
                logprob_start_len=logprob_start_len,
                top_logprobs_num=top_logprobs_num,
                require_reasoning=require_reasoning,
            )
            for uid, prompt, params in zip(uids, prompts, sampling_params, strict=True)
        ]

        async def collect(uid: int, return_loop_steps: bool) -> dict[str, Any]:
            text = []
            decode_depths: list[tuple[int, int]] = []
            state = self.rid_to_state[uid]
            return_logprob = state.return_logprob
            async for reply in self._wait_one_response(uid):
                text.append(reply.incremental_output)
                if return_logprob and isinstance(reply, ScoredStrOutput):
                    state.append_logprobs(reply)
                if return_loop_steps and (pair := getattr(reply, "decode_token_loop_steps", None)):
                    token_id, depth = pair
                    decode_depths.append((token_id, depth))
                if reply.finished:
                    result = {
                        "text": reply.text if reply.text is not None else "".join(text),
                        "token_ids": reply.token_ids or [],
                        "meta_info": state.build_meta_info(str(uid), reply),
                    }
                    if return_logprob:
                        result["meta_info"].update(state.logprob_meta_info(reply.completion_tokens))
                    if return_loop_steps:
                        result["meta_info"]["decode_token_loop_steps"] = decode_depths
                    return result
            raise RuntimeError("Request ended without a completed response.")

        tasks = []
        dispatch_started = False
        try:
            tokenized_requests = [await self._tokenize_one_request(obj) for obj in requests]
            dispatch_started = True
            await self._send_batch_request(tokenized_requests)
            tasks = [
                asyncio.create_task(collect(uid, params.return_loop_steps))
                for uid, params in zip(uids, sampling_params, strict=True)
            ]
            return await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # A started waiter that ends early aborts its own request and drops its state.
            unfinished = (
                [uid for uid in uids if uid in self.rid_to_state] if dispatch_started else []
            )
            if not self.closed:
                await asyncio.gather(
                    *(self.abort_request(uid) for uid in unfinished), return_exceptions=True
                )
            raise
        finally:
            for uid in uids:
                self.rid_to_state.pop(uid, None)

    async def generate_request(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: list[SamplingParams],
        *,
        return_logprob: bool = False,
        logprob_start_len: int = -1,
        top_logprobs_num: int = 0,
        require_reasoning: bool = False,
    ) -> AsyncIterator[list[dict[str, Any]]]:
        """Submit a Python batch and yield its completed outputs in input order."""
        self.auto_create_handle_loop()
        if not prompts:
            yield []
            return
        yield await self._handle_batch_request(
            prompts,
            sampling_params,
            return_logprob=return_logprob,
            logprob_start_len=logprob_start_len,
            top_logprobs_num=top_logprobs_num,
            require_reasoning=require_reasoning,
        )

    async def _abort_quietly(self, uid: int) -> None:
        """Abort a request whose waiter ended early, ignoring a closing frontend."""
        await asyncio.gather(self.abort_request(uid), return_exceptions=True)

    async def abort_request(self, uid: int) -> None:
        self.rid_to_state.pop(uid, None)
        logger.warning("Aborting request for user %s", uid)
        self.auto_create_handle_loop()
        await self.send_to_scheduler.put(AbortReq(uid=uid))

    async def scheduler_request(self, request_type: type[SchedulerControlReq]) -> dict[str, Any]:
        """Wait for a TP-wide scheduler control operation to complete at idle."""
        self.auto_create_handle_loop()
        uid = self.uid_counter
        self.uid_counter += 1
        future = asyncio.get_running_loop().create_future()
        self.control_futures[uid] = future
        try:
            await self.send_to_scheduler.put(request_type(uid=uid))
            reply = await future
            if reply.error is not None:
                raise RuntimeError(reply.error)
            return reply.result
        finally:
            self.control_futures.pop(uid, None)

    async def freeze_gc(self) -> None:
        """Send a freeze_gc message to the scheduler first, then freeze locally."""
        await self.send_to_scheduler.put(FreezeGCReq())
        freeze_gc("Tokenizer Manager")

    def shutdown(self) -> None:
        """Stop frontend tasks and close the IPC sockets owned by this manager."""
        if self.closed:
            return
        self.closed = True
        self._fail_requests(RuntimeError("The inference engine is shut down."))
        for task in (self.handle_task, self.watchdog_task):
            if task is not None:
                task.cancel()
        for channel in (self.send_to_scheduler, self.recv_from_detokenizer):
            channel.stop()

    async def close(self) -> None:
        self.shutdown()
        tasks = [task for task in (self.handle_task, self.watchdog_task) if task is not None]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
