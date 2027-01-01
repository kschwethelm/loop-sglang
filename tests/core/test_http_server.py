from __future__ import annotations

import asyncio
import dataclasses
import json
import socket
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncIterator, Callable
from unittest.mock import Mock

import aiohttp
import loopsgl.distributed.info as distributed_info
import pytest
import torch
import uvicorn
from loopsgl.core import Req, SamplingParams
from loopsgl.distributed import DistributedInfo
from loopsgl.entrypoints import http_server
from loopsgl.entrypoints.openai.protocol import ChatCompletionRequest
from loopsgl.entrypoints.openai.serving_chat import OpenAIServingChat
from loopsgl.entrypoints.openai.serving_completions import OpenAIServingCompletion
from loopsgl.layers.logits_processor import LogitsProcessorOutput
from loopsgl.managers.base_scheduler import BaseScheduler
from loopsgl.managers.detokenizer_manager import DetokenizerManager
from loopsgl.managers.io_struct import (
    AbortReq,
    GenerateReqInput,
    StrOutput,
    TokenIDOutput,
    TokenizedGenerateReqInput,
)
from loopsgl.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from loopsgl.managers.tokenizer_manager import TokenizerManager
from loopsgl.parser.code_completion_parser import generate_completion_prompt
from loopsgl.server_args import ServerArgs

# The usage details of a request without reasoning, from a server without --enable-cache-report.
NO_USAGE_DETAILS = {
    "prompt_tokens_details": None,
    "reasoning_tokens": 0,
    "completion_tokens_details": {"reasoning_tokens": 0},
}


@asynccontextmanager
async def serve_app(app: object) -> AsyncIterator[str]:
    """Serve an application on an owned localhost socket and reap its task."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        for _ in range(1000):
            if server.started:
                break
            if task.done():
                await task
                raise RuntimeError("Test HTTP server failed to start.")
            await asyncio.sleep(0.01)
        else:
            raise TimeoutError("Test HTTP server failed to become ready.")
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=10)
        sock.close()


class NativeTestManager(TokenizerManager):
    """Exercise frontend preparation with CPU result processing and detokenization."""

    # The token sampled at the output limit; 2 is EOS, any other token ends on length.
    final_token = 2

    def auto_create_handle_loop(self) -> None:
        self._raise_if_unavailable()

    async def _send_one_request(self, obj: TokenizedGenerateReqInput) -> None:
        req = Req(
            obj.uid,
            obj.input_ids,
            obj.sampling_params,
            return_logprob=obj.return_logprob,
            top_logprobs_num=obj.top_logprobs_num,
        )
        prompt_len = len(obj.input_ids)
        cache = Mock()
        cache.lazy_free_region = nullcontext
        processor = SchedulerBatchResultProcessor(
            tokenizer=self.tokenizer,
            eos_token_ids={2},
            cache_manager=cache,
            decode_manager=Mock(),
            free_req_resources=Mock(),
            prefix_insert_limit=lambda req: None,
            loop_steps=4,
            prefill_loop_steps=4,
        )
        detokenizer = DetokenizerManager.__new__(DetokenizerManager)
        detokenizer.tokenizer = self.tokenizer
        detokenizer.decode_map = {}
        # A prefill-only request (max_new_tokens=0) still samples one token in the prefill.
        steps = max(obj.sampling_params.max_new_tokens, 1)
        for index in range(steps):
            token = self.final_token if index == steps - 1 else 8
            outputs = processor.process_batch_result(
                SimpleNamespace(
                    batch=SimpleNamespace(is_prefill=False),
                    reqs=[req],
                    is_middle_chunks=[False],
                    logits_metadata=SimpleNamespace(
                        output_positions_cpu=[prompt_len + index], prompt_lens_cpu=[prompt_len]
                    ),
                ),
                SimpleNamespace(
                    next_tokens_cpu=torch.tensor([token]),
                    # Token i scores -(i + 1); token 9 is the runner-up, 0.5 lower.
                    logits_output=LogitsProcessorOutput(
                        next_token_logprobs=torch.tensor([-1.0 - index]),
                        next_token_top_logprobs_val=torch.tensor([[-1.0 - index, -1.5 - index]]),
                        next_token_top_logprobs_idx=torch.tensor([[token, 9]]),
                    ),
                ),
            )
            self.rid_to_state[obj.uid].out_list.extend(detokenizer.detokenize(outputs))
        self.rid_to_state[obj.uid].event.set()


@pytest.mark.parametrize("stream", [False, True])
def test_native_generation_contract(
    stream: bool, tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native responses retain generated EOS counts through the production metadata path."""
    cuda_initialized = torch.cuda.is_initialized()
    args = ServerArgs(
        model_path=str(tiny_checkpoint("ouro")), dtype=torch.bfloat16, tp_info=DistributedInfo(0, 1)
    )
    manager = NativeTestManager(args)
    monkeypatch.setattr(http_server, "_GLOBAL_STATE", manager)

    async def check() -> None:
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                async with session.get(url + "/health") as response:
                    assert response.status == 200
                payload = {
                    "input_ids": [8, 9],
                    "sampling_params": {"max_new_tokens": 2},
                    "stream": stream,
                }
                async with session.post(url + "/generate", json=payload) as response:
                    assert response.status == 200, await response.text()
                    if stream:
                        events = [
                            line[6:]
                            for line in (await response.text()).splitlines()
                            if line.startswith("data: ")
                        ]
                        assert events[-1] == "[DONE]"
                        result = json.loads(events[-2])
                    else:
                        result = await response.json()
                assert result["meta_info"] == {
                    "id": "0",
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "finish_reason": {"type": "stop", "matched": 2},
                    "num_retractions": 0,
                    "reasoning_tokens": 0,
                    "cached_tokens": 0,
                    "cached_tokens_details": None,
                }
                assert result["text"] == "t8"
                for invalid in (
                    {"prompt": "t8", "max_tokens": 2},
                    {"text": "t8", "input_ids": [8]},
                    {"text": ""},
                    {"input_ids": []},
                    {"input_ids": [True]},
                    {"input_ids": [64]},
                    {"input_ids": [8], "sampling_params": {"max_tokens": 2}},
                ):
                    async with session.post(url + "/generate", json=invalid) as response:
                        assert response.status == 400
                assert not manager.rid_to_state
        finally:
            await manager.close()

    asyncio.run(check())
    # The default temperature of 0 is normalized to greedy sampling, as in SGLang.
    params = SamplingParams()
    assert (
        params.max_new_tokens,
        params.temperature,
        params.skip_special_tokens,
        params.top_k,
        params.is_greedy,
    ) == (128, 1.0, False, 1, True)
    assert torch.cuda.is_initialized() == cuda_initialized


def test_abort_preserves_completion_count(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scheduler aborts retain native metadata and the last generated count, including zero."""
    from loopsgl.utils.hf_transformers import get_tokenizer

    monkeypatch.setattr(distributed_info, "_TP_INFO", DistributedInfo(0, 1))
    manager = DetokenizerManager.__new__(DetokenizerManager)
    manager.tokenizer = get_tokenizer(str(tiny_checkpoint("ouro")))
    manager.decode_map = {}
    for uid, count in ((0, 0), (1, 1)):
        if count:
            manager.detokenize([TokenIDOutput(uid, 8, False, completion_tokens=1)])
        scheduler = SimpleNamespace(
            send_result=Mock(),
            retraction_manager=SimpleNamespace(abort_req=Mock(return_value=True)),
        )
        BaseScheduler._process_one_msg(scheduler, AbortReq(uid))
        (messages,) = scheduler.send_result.call_args.args
        (output,) = manager.detokenize(messages)
        assert output.completion_tokens == count
        assert output.finish_reason == {
            "type": "abort",
            "message": "Aborted",
            "status_code": None,
            "err_type": None,
        }
        assert output.token_ids == ([8] if count else [])


def test_native_disconnect_aborts_request(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing a native stream schedules abort work outside the cancelled response task."""
    args = ServerArgs(
        model_path=str(tiny_checkpoint("ouro")),
        dtype=torch.bfloat16,
        tp_info=DistributedInfo(0, 1),
    )
    manager = NativeTestManager(args)
    monkeypatch.setattr(http_server, "_GLOBAL_STATE", manager)

    async def check() -> None:
        aborted = asyncio.Event()

        async def hold_request(obj: TokenizedGenerateReqInput) -> None:
            pass

        async def abort_request(uid: int) -> None:
            # Scheduler IPC can suspend while the HTTP response task is being cancelled.
            await asyncio.sleep(0.01)
            manager.rid_to_state.pop(uid, None)
            aborted.set()

        monkeypatch.setattr(manager, "_send_one_request", hold_request)
        monkeypatch.setattr(manager, "abort_request", abort_request)
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                response = await session.post(
                    url + "/generate",
                    json={
                        "input_ids": [8, 9],
                        "sampling_params": {"max_new_tokens": 4},
                        "stream": True,
                    },
                )
                assert response.status == 200
                response.close()
                await asyncio.wait_for(aborted.wait(), timeout=5)
                assert not manager.rid_to_state
        finally:
            await manager.close()

    asyncio.run(check())


# A string-format template that renders each message's keys, so tests see what the template received.
_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{ message['role'] }} {{ message['content'] }} "
    "{%- if message.reasoning_content is defined %}reasoning {{ message.reasoning_content }} "
    "{%- endif %}"
    "{%- endfor %}"
)


class ChatTestManager(NativeTestManager):
    """Admit requests through the scheduler's message check before generating on CPU."""

    async def _send_one_request(self, obj: TokenizedGenerateReqInput) -> None:
        admitted: list[TokenizedGenerateReqInput] = []
        scheduler = SimpleNamespace(
            model_runner=SimpleNamespace(max_seq_len=self.max_req_len),
            prefill_manager=SimpleNamespace(add_one_req=admitted.append),
        )
        BaseScheduler._process_one_msg(scheduler, obj)
        (obj,) = admitted
        await super()._send_one_request(obj)


def _chat_manager(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch, **server_args: object
) -> ChatTestManager:
    monkeypatch.setattr(distributed_info, "_TP_INFO", DistributedInfo(0, 1))
    args = ServerArgs(
        model_path=str(tiny_checkpoint("ouro")),
        dtype=torch.bfloat16,
        tp_info=DistributedInfo(0, 1),
        **server_args,
    )
    manager = ChatTestManager(args)
    manager.tokenizer.chat_template = _CHAT_TEMPLATE
    monkeypatch.setattr(http_server, "_GLOBAL_STATE", manager)
    _set_serving_handlers(manager, monkeypatch)
    return manager


@pytest.fixture
def chat_server(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> ChatTestManager:
    return _chat_manager(tiny_checkpoint, monkeypatch)


def _set_serving_handlers(manager: TokenizerManager, monkeypatch: pytest.MonkeyPatch) -> None:
    state = http_server.app.state
    monkeypatch.setattr(
        state, "openai_serving_completion", OpenAIServingCompletion(manager), raising=False
    )
    monkeypatch.setattr(state, "openai_serving_chat", OpenAIServingChat(manager), raising=False)


def _post_all(
    manager: TokenizerManager,
    payloads: list[dict | tuple[str, dict]],
    path: str = "/v1/chat/completions",
) -> list[tuple[int, dict]]:
    """Post payloads to ``path``, or (path, payload) pairs, in order on one server."""

    async def run() -> list[tuple[int, dict]]:
        results = []
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                for item in payloads:
                    url_path, payload = item if isinstance(item, tuple) else (path, item)
                    async with session.post(url + url_path, json=payload) as response:
                        results.append((response.status, await response.json()))
        finally:
            await manager.close()
        return results

    return asyncio.run(run())


def _post_stream(manager: TokenizerManager, payload: dict) -> tuple[int, str, str]:
    """Post a streaming chat request and return its status, content type and body."""

    async def run() -> tuple[int, str, str]:
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                async with session.post(url + "/v1/chat/completions", json=payload) as response:
                    return response.status, response.content_type, await response.text()
        finally:
            await manager.close()

    return asyncio.run(run())


def _stream_chunks(body: str) -> list[dict]:
    events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    return [json.loads(event) for event in events[:-1]]


def test_chat_output_limit_defaults_to_the_remaining_context(chat_server: ChatTestManager) -> None:
    """max_completion_tokens wins over max_tokens; without either, output fills the context."""
    # The template renders "user t8 t9", three prompt tokens.
    messages = [{"role": "user", "content": "t8 t9"}]
    cases = [
        ({}, chat_server.max_req_len),
        ({"max_tokens": 5}, None),
        ({"max_completion_tokens": 3, "max_tokens": 5}, None),
        ({"max_tokens": chat_server.max_req_len - 3}, chat_server.max_req_len),
    ]
    results = _post_all(
        chat_server, [{"model": "m", "messages": messages, **params} for params, _ in cases]
    )
    completion_tokens = []
    for (params, total), (status, body) in zip(cases, results, strict=True):
        assert status == 200, body
        usage = body["usage"]
        assert usage["prompt_tokens"] == 3
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        if total is not None:
            assert usage["total_tokens"] == total
        completion_tokens.append(usage["completion_tokens"])
        assert body["choices"][0]["finish_reason"] == "stop"
    assert completion_tokens[1:3] == [5, 3]


def test_default_output_limit_finishes_on_length(chat_server: ChatTestManager) -> None:
    """Without an output limit and without EOS, generation stops on length at the context."""
    chat_server.final_token = 8
    ((status, body),) = _post_all(
        chat_server, [{"model": "m", "messages": [{"role": "user", "content": "t8 t9"}]}]
    )
    assert status == 200, body
    assert body["usage"]["total_tokens"] == chat_server.max_req_len
    assert body["choices"][0]["finish_reason"] == "length"


def test_zero_output_limit_runs_prefill_only(chat_server: ChatTestManager) -> None:
    """A zero limit wins over max_tokens and returns an empty completion finished on length."""
    messages = [{"role": "user", "content": "t8 t9"}]
    chat_payloads = [
        {"model": "m", "messages": messages, "max_tokens": 0},
        {"model": "m", "messages": messages, "max_completion_tokens": 0, "max_tokens": 5},
    ]
    native_payload = {"input_ids": [8, 9], "sampling_params": {"max_new_tokens": 0}}
    *chat_results, (native_status, native) = _post_all(
        chat_server, [*chat_payloads, ("/generate", native_payload)]
    )
    for status, body in chat_results:
        assert status == 200, body
        (choice,) = body["choices"]
        assert choice["message"]["content"] == ""
        assert choice["finish_reason"] == "length"
        assert body["usage"]["completion_tokens"] == 0
        assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"]
    assert native_status == 200, native
    assert native["text"] == ""
    assert native["meta_info"]["completion_tokens"] == 0
    assert native["meta_info"]["finish_reason"] == {"type": "length", "length": 0}
    assert not chat_server.rid_to_state


def test_output_limit_above_the_context_is_rejected(chat_server: ChatTestManager) -> None:
    """A limit above the remaining context returns SGLang's 400 messages, also for huge values."""
    context = chat_server.max_req_len
    messages = [{"role": "user", "content": "t8 t9"}]
    payloads = [
        {"model": "m", "messages": messages, "max_tokens": context + 1},
        {"model": "m", "messages": messages, "max_completion_tokens": 2**64},
        {"model": "m", "messages": messages, "max_tokens": context},
    ]
    native_payload = {"input_ids": [8, 9], "sampling_params": {"max_new_tokens": 2**64}}
    *results, (native_status, native_error) = _post_all(
        chat_server, [*payloads, ("/generate", native_payload)]
    )
    assert [status for status, _ in results] == [400, 400, 400]
    assert [error["message"] for _, error in results] == [
        f"max_completion_tokens is too large: {context + 1}."
        f"This model supports at most {context} completion tokens.",
        f"max_completion_tokens is too large: {2**64}."
        f"This model supports at most {context} completion tokens.",
        "Requested token count exceeds the model's maximum context length. "
        f"This model's maximum context length is {context} tokens on this server. "
        f"You requested a total of {context + 3} tokens: 3 tokens from the input messages and "
        f"{context} tokens for the completion. Please reduce the number of tokens in the input "
        "messages or the completion to fit within the limit.",
    ]
    assert native_status == 400
    assert (
        "Requested token count exceeds the model's maximum context length."
        in (native_error["detail"])
    )
    assert not chat_server.rid_to_state


def test_auto_truncate_lowers_the_limit_and_the_input(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With --allow-auto-truncate, a large limit is lowered and an over-long input is truncated."""
    manager = _chat_manager(tiny_checkpoint, monkeypatch, allow_auto_truncate=True)
    context = manager.max_req_len
    too_long = " ".join(["t8"] * context)
    payloads = [
        {"model": "m", "messages": [{"role": "user", "content": "t8 t9"}], "max_tokens": 2**20},
        {"model": "m", "messages": [{"role": "user", "content": too_long}]},
    ]
    results = _post_all(manager, payloads)
    for status, body in results:
        assert status == 200, body
        assert body["usage"]["total_tokens"] == context
    assert results[1][1]["usage"] == {
        "prompt_tokens": manager.max_req_input_len,
        "completion_tokens": context - manager.max_req_input_len,
        "total_tokens": context,
        **NO_USAGE_DETAILS,
    }


def test_native_generation_without_output_limit(chat_server: ChatTestManager) -> None:
    """A null max_new_tokens fills the context; exit replay still needs an explicit budget."""

    async def run() -> list[tuple[int, dict]]:
        results = []
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                for params in (
                    {"max_new_tokens": None},
                    {"max_new_tokens": None, "replay_exit_depths": [2]},
                ):
                    payload = {"input_ids": [8, 9], "sampling_params": params}
                    async with session.post(url + "/generate", json=payload) as response:
                        results.append((response.status, await response.json()))
        finally:
            await chat_server.close()
        return results

    (status, body), (error_status, error) = asyncio.run(run())
    assert status == 200, body
    assert body["meta_info"]["completion_tokens"] == chat_server.max_req_len - 2
    assert (error_status, error) == (
        400,
        {"detail": "Recorded exit replay requires max_new_tokens."},
    )


def test_completion_prompt_keeps_sglang_default_limit(chat_server: ChatTestManager) -> None:
    """Completions keep SGLang's CompletionRequest default of 16 tokens and report usage."""
    ((status, body),) = _post_all(
        chat_server, [{"model": "m", "prompt": "t8 t9"}], path="/v1/completions"
    )
    assert status == 200, body
    assert body["id"].startswith("cmpl-")
    assert body["object"] == "text_completion"
    assert body["model"] == "m"
    assert body["choices"] == [
        {
            "index": 0,
            "text": " ".join(["t8"] * 15),
            "logprobs": None,
            "finish_reason": "stop",
            "matched_stop": 2,
        }
    ]
    assert body["usage"] == {
        "prompt_tokens": 2,
        "completion_tokens": 16,
        "total_tokens": 18,
        **NO_USAGE_DETAILS,
    }
    assert not chat_server.rid_to_state


@pytest.mark.parametrize("stream", [False, True])
def test_logprobs(chat_server: ChatTestManager, stream: bool) -> None:
    """Every endpoint returns the score of each token once, also of tokens without text."""
    options = {"model": "m", "max_tokens": 3, "stream": stream}
    messages = [{"role": "user", "content": "t8"}]
    params = {"max_new_tokens": 3}
    native = {"input_ids": [8, 9], "sampling_params": params, "stream": stream}
    requests = [
        ("/v1/completions", {**options, "prompt": "t8", "logprobs": 2}),
        ("/v1/completions", {**options, "prompt": "t8", "logprobs": 0, "echo": True}),
        (
            "/v1/chat/completions",
            {**options, "messages": messages, "logprobs": True, "top_logprobs": 2},
        ),
        ("/v1/chat/completions", {**options, "messages": messages, "logprobs": True}),
        ("/generate", {**native, "return_logprob": True, "top_logprobs_num": 2}),
        ("/generate", {**native, "return_logprob": True, "return_text_in_logprobs": True}),
    ]

    async def run() -> list[list[dict]]:
        results = []
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                for path, payload in requests:
                    async with session.post(url + path, json=payload) as response:
                        body = await response.text()
                        assert response.status == 200, body
                        results.append(_stream_chunks(body) if stream else [json.loads(body)])
        finally:
            await chat_server.close()
        return results

    *openai, native_top, native_text = asyncio.run(run())
    token_text = {token: chat_server.tokenizer.decode([token]) for token in (2, 8, 9)}
    tokens, scores = [8, 8, 2], [-1.0, -2.0, -3.0]
    texts = [token_text[token] for token in tokens]
    completion_top, completion_zero, chat_top, chat = (
        [
            choice["logprobs"]
            for reply in replies
            for choice in reply["choices"]
            if choice["logprobs"] is not None
        ]
        for replies in openai
    )
    for replies in (completion_top, completion_zero):
        assert [text for reply in replies for text in reply["tokens"]] == texts
        assert [score for reply in replies for score in reply["token_logprobs"]] == scores
    assert [row for reply in completion_top for row in reply["top_logprobs"]] == [
        {text: score, token_text[9]: score - 0.5} for text, score in zip(texts, scores)
    ]
    assert not any(reply["top_logprobs"] for reply in completion_zero)
    for replies, has_top in ((chat_top, True), (chat, False)):
        content = [entry for reply in replies for entry in reply["content"]]
        assert [(entry["token"], entry["logprob"]) for entry in content] == list(zip(texts, scores))
        assert [bytes(entry["bytes"]).decode() for entry in content] == texts
        assert [
            [(top["token"], top["logprob"]) for top in entry["top_logprobs"]] for entry in content
        ] == [
            [(text, score), (token_text[9], score - 0.5)] if has_top else []
            for text, score in zip(texts, scores)
        ]
    # /generate streams cumulative lists.
    for index, reply in enumerate(native_top):
        count = index + 1 if stream else 3
        meta_info = reply["meta_info"]
        assert meta_info["input_token_logprobs"] == meta_info["input_top_logprobs"] == []
        assert meta_info["output_token_logprobs"] == [
            [score, token, None] for score, token in zip(scores[:count], tokens)
        ]
        assert meta_info["output_top_logprobs"] == [
            [[score, token, None], [score - 0.5, 9, None]]
            for score, token in zip(scores[:count], tokens)
        ]
    assert native_text[-1]["meta_info"]["output_token_logprobs"] == [
        list(row) for row in zip(scores, tokens, texts)
    ]
    assert "output_top_logprobs" not in native_text[-1]["meta_info"]
    assert not chat_server.rid_to_state


def test_input_logprobs_need_a_whole_prefill(chat_server: ChatTestManager) -> None:
    """The scores of prompt tokens are rejected on a server that caches or splits prompts."""
    native = {"input_ids": [8, 9], "sampling_params": {"max_new_tokens": 2}}
    results = _post_all(
        chat_server,
        [
            ("/generate", {**native, "return_logprob": True, "logprob_start_len": 0}),
            ("/v1/completions", {"model": "m", "prompt": "t8", "echo": True, "logprobs": 1}),
        ],
    )
    for status, body in results:
        assert status == 400
        assert "Input logprobs/forced decoding require" in body.get("message", body.get("detail"))
    assert not chat_server.rid_to_state


def test_completion_prompts(chat_server: ChatTestManager) -> None:
    """Text, token-ID and one-element list prompts complete; echo prepends the prompt."""
    vocab_size = chat_server.server_args.model_config.vocab_size
    payloads = [
        {"prompt": "t8 t9", "max_tokens": 2, "echo": True},
        {"prompt": [8, 9], "max_tokens": 2, "echo": True},
        {"prompt": ["t8 t9"], "max_tokens": 2},
        {"prompt": [[8, 9]], "max_tokens": 2},
        {"prompt": ""},
        {"prompt": ["t8", ""]},
        {"prompt": [8, vocab_size]},
        {"prompt": "t8", "n": 2},
        {"prompt": "t8", "logprobs": -1},
        {"prompt": "t8", "suffix": "t9", "best_of": 2},
        {"prompt": "t8", "logit_bias": {"8": 1.0}, "min_p": 0.1},
        {"prompt": "t8", "response_format": {"type": "json_object"}},
        {"prompt": "t8", "max_tokens": 0},
    ]
    results = _post_all(
        chat_server, [{"model": "m", **payload} for payload in payloads], path="/v1/completions"
    )
    texts = [body["choices"][0]["text"] for _, body in results[:4]]
    decoded = chat_server.tokenizer.decode([8, 9], skip_special_tokens=True)
    assert texts == ["t8 t9t8", decoded + "t8", "t8", "t8"]
    assert [status for status, _ in results[:4]] == [200] * 4
    assert [(status, body["message"]) for status, body in results[4:12]] == [
        (400, "Prompt cannot be empty"),
        (400, "Prompt cannot be empty"),
        (400, "input_ids must contain token IDs within the model vocabulary."),
        (400, "n > 1 is not supported."),
        (400, f"logprobs must be in [0, {vocab_size}], got -1."),
        (400, "suffix needs a completion template; set --completion-template."),
        (400, "logit_bias, min_p are not supported."),
        (400, "response_format is not supported."),
    ]
    assert results[12][0] == 400
    assert not chat_server.rid_to_state


@pytest.mark.parametrize("prompts", [["t8 t9", "t10", "t11 t8 t9"], [[8, 9], [10], [11, 8, 9]]])
def test_completion_batch(chat_server: ChatTestManager, prompts: list) -> None:
    """Every prompt of a batch gets the choice at its index, and usage counts all of them."""
    payload = {"model": "m", "prompt": prompts, "max_tokens": 2, "echo": True}
    too_long = "t10 " * 10_000 if isinstance(prompts[0], str) else [10] * 10_000
    invalid = {**payload, "prompt": [prompts[0], too_long]}
    (status, body), (invalid_status, _) = _post_all(
        chat_server, [payload, invalid], path="/v1/completions"
    )
    assert status == 200, body
    decode = chat_server.tokenizer.decode
    echoes = [p if isinstance(p, str) else decode(p, skip_special_tokens=True) for p in prompts]
    assert [choice["index"] for choice in body["choices"]] == [0, 1, 2]
    assert [choice["text"] for choice in body["choices"]] == [echo + "t8" for echo in echoes]
    assert body["usage"]["prompt_tokens"] == 6
    assert body["usage"]["completion_tokens"] == 6
    # One prompt that is too long fails the batch, and leaves no request behind.
    assert invalid_status == 400
    assert not chat_server.rid_to_state


def test_completion_batch_stream(chat_server: ChatTestManager) -> None:
    """A streamed batch sends the chunks of all prompts with their index."""
    payload = {
        "model": "m",
        "prompt": ["t8 t9", "t10"],
        "max_tokens": 3,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    status, events = _stream_events(chat_server, "/v1/completions", payload)
    assert status == 200, events
    *chunks, usage_chunk, done = events
    assert done == "[DONE]"
    choices = [chunk["choices"][0] for chunk in chunks]
    for index in range(2):
        mine = [choice for choice in choices if choice["index"] == index]
        assert "".join(choice["text"] for choice in mine) == "t8 t8"
        assert [choice["finish_reason"] for choice in mine] == [None, None, "stop"]
    assert usage_chunk["usage"]["prompt_tokens"] == 3
    assert usage_chunk["usage"]["completion_tokens"] == 6
    assert not chat_server.rid_to_state


def test_completion_template(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A suffix is rendered with the template, from its name or its file."""
    assert generate_completion_prompt("a", "b", "qwen_coder") == (
        "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>"
    )
    template = {
        "name": "test",
        "fim_begin_token": "t8 ",
        "fim_middle_token": " t9 ",
        "fim_end_token": " t10",
        "fim_position": "MIDDLE",
    }
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template))
    manager = _chat_manager(tiny_checkpoint, monkeypatch, completion_template=str(path))
    payload = {"model": "m", "prompt": "t11", "max_tokens": 2}
    results = _post_all(
        manager,
        [payload, {**payload, "suffix": "t12"}, {**payload, "suffix": "t12", "prompt": [11]}],
        path="/v1/completions",
    )
    assert [status for status, _ in results] == [200, 200, 400]
    # The prompt becomes "t8 t11 t9 t12 t10".
    assert [body["usage"]["prompt_tokens"] for _, body in results[:2]] == [1, 5]


def _stream_events(
    manager: TokenizerManager, path: str, payload: dict
) -> tuple[int, list[dict | str]]:
    async def run() -> tuple[int, list[dict | str]]:
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                async with session.post(url + path, json=payload) as response:
                    body = await response.text()
                    if response.status != 200:
                        return response.status, [json.loads(body)]
                    events = [
                        line[len("data: ") :]
                        for line in body.splitlines()
                        if line.startswith("data: ")
                    ]
                    return response.status, [
                        event if event == "[DONE]" else json.loads(event) for event in events
                    ]
        finally:
            await manager.close()

    return asyncio.run(run())


def test_completion_stream_reports_usage(chat_server: ChatTestManager) -> None:
    """Streamed completions are text_completion chunks with continuous and final usage."""
    payload = {
        "model": "m",
        "prompt": "t8 t9",
        "max_tokens": 3,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    status, events = _stream_events(chat_server, "/v1/completions", payload)
    assert status == 200, events
    *chunks, usage_chunk, done = events
    assert done == "[DONE]"
    assert {chunk["object"] for chunk in chunks} == {"text_completion"}
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "t8 t8"
    assert [chunk["choices"][0]["finish_reason"] for chunk in chunks] == [None, None, "stop"]
    assert [chunk["usage"]["completion_tokens"] for chunk in chunks] == [1, 2, 3]
    assert usage_chunk == {
        "id": chunks[0]["id"],
        "object": "text_completion",
        "created": usage_chunk["created"],
        "model": "m",
        "choices": [],
        # The final usage chunk of a completion drops null fields.
        "usage": {
            "prompt_tokens": 2,
            "total_tokens": 5,
            "completion_tokens": 3,
            "reasoning_tokens": 0,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }
    assert not chat_server.rid_to_state


@pytest.mark.parametrize("include_usage", [False, True])
def test_chat_stream_usage_chunk(chat_server: ChatTestManager, include_usage: bool) -> None:
    """stream_options.include_usage adds a final chunk with empty choices and the usage."""
    payload = {
        "model": "m",
        "messages": [{"role": "user", "content": "t8 t9"}],
        "max_tokens": 2,
        "stream": True,
        "stream_options": {"include_usage": include_usage},
    }
    status, events = _stream_events(chat_server, "/v1/chat/completions", payload)
    assert status == 200, events
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert "usage" not in chunks[0]
    if not include_usage:
        assert all(chunk["choices"] for chunk in chunks)
        return
    usage_chunk = chunks[-1]
    assert usage_chunk["choices"] == []
    assert usage_chunk["object"] == "chat.completion.chunk"
    prompt_tokens = len(chat_server.tokenizer.encode("user t8 t9 "))
    assert usage_chunk["usage"] == {
        "prompt_tokens": prompt_tokens,
        "total_tokens": prompt_tokens + 2,
        "completion_tokens": 2,
        **NO_USAGE_DETAILS,
    }


def test_chat_stream_continuous_usage(chat_server: ChatTestManager) -> None:
    """continuous_usage_stats attaches the running usage to each content chunk."""
    payload = {
        "model": "m",
        "messages": [{"role": "user", "content": "t8 t9"}],
        "max_tokens": 3,
        "stream": True,
        "stream_options": {"continuous_usage_stats": True},
    }
    status, events = _stream_events(chat_server, "/v1/chat/completions", payload)
    assert status == 200, events
    content_chunks = [
        chunk
        for chunk in events[:-1]
        if chunk["choices"] and chunk["choices"][0]["delta"].get("content")
    ]
    assert [chunk["usage"]["completion_tokens"] for chunk in content_chunks] == [1, 2]
    assert all("usage" not in chunk for chunk in events[:-1] if chunk not in content_chunks)


def test_chat_stream_context_error_returns_400(chat_server: ChatTestManager) -> None:
    """A streamed prompt that does not fit fails with 400 before the stream starts."""
    too_long = " ".join(["t8"] * chat_server.max_req_input_len)
    payload = {"model": "m", "messages": [{"role": "user", "content": too_long}], "stream": True}
    status, (error,) = _stream_events(chat_server, "/v1/chat/completions", payload)
    assert status == 400
    assert error["type"] == "BadRequestError"
    assert error["message"].startswith("Input length")
    assert not chat_server.rid_to_state


def test_completion_stream_context_error_returns_400(chat_server: ChatTestManager) -> None:
    """A streamed completion that does not fit fails with 400 before the stream starts."""
    payload = {"model": "m", "prompt": [8] * chat_server.max_req_len, "stream": True}
    status, (error,) = _stream_events(chat_server, "/v1/completions", payload)
    assert status == 400
    assert error["type"] == "BadRequestError"
    assert error["message"].startswith("Input length")
    assert not chat_server.rid_to_state


def test_server_default_includes_stream_usage(
    chat_server: ChatTestManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--stream-response-default-include-usage adds the usage chunk without stream_options."""
    monkeypatch.setattr(
        chat_server,
        "server_args",
        dataclasses.replace(chat_server.server_args, stream_response_default_include_usage=True),
    )
    payload = {
        "model": "m",
        "messages": [{"role": "user", "content": "t8"}],
        "max_tokens": 2,
        "stream": True,
    }
    status, events = _stream_events(chat_server, "/v1/chat/completions", payload)
    assert status == 200, events
    assert events[-2]["choices"] == []
    assert events[-2]["usage"]["completion_tokens"] == 2


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "t8"}]}),
        ("/v1/completions", {"prompt": "t8"}),
    ],
)
def test_openai_stream_disconnect_aborts_request(
    chat_server: ChatTestManager, monkeypatch: pytest.MonkeyPatch, path: str, payload: dict
) -> None:
    """A client that leaves mid-stream aborts its unfinished request."""

    async def check() -> None:
        aborted = asyncio.Event()

        async def first_piece_only(obj: TokenizedGenerateReqInput) -> None:
            state = chat_server.rid_to_state[obj.uid]
            state.out_list.append(
                StrOutput(uid=obj.uid, incremental_output="t8", finished=False, completion_tokens=1)
            )
            state.event.set()

        async def abort_request(uid: int) -> None:
            await asyncio.sleep(0.01)
            chat_server.rid_to_state.pop(uid, None)
            aborted.set()

        monkeypatch.setattr(chat_server, "_send_one_request", first_piece_only)
        monkeypatch.setattr(chat_server, "abort_request", abort_request)
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                response = await session.post(
                    url + path, json={"model": "m", "stream": True, **payload}
                )
                assert response.status == 200
                assert (await response.content.readline()).startswith(b"data: ")
                response.close()
                await asyncio.wait_for(aborted.wait(), timeout=5)
                assert not chat_server.rid_to_state
        finally:
            await chat_server.close()

    asyncio.run(check())


def test_invalid_stops_leave_no_request_state(chat_server: ChatTestManager) -> None:
    """Sampling parameters are checked before a request allocates response state."""
    stops = ["a"] * 33
    results = _post_all(
        chat_server,
        [
            {"model": "m", "messages": [{"role": "user", "content": "t8"}], "stop": stops},
            ("/v1/completions", {"model": "m", "prompt": "t8", "stop": stops}),
        ],
    )
    assert [status for status, _ in results] == [400, 400]
    assert not chat_server.rid_to_state


def test_chat_template_receives_flattened_text_parts(
    chat_server: ChatTestManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Text parts of every role and the developer role reach the template as SGLang passes them."""
    rendered: list[list[dict]] = []
    apply_chat_template = chat_server.tokenizer.apply_chat_template

    def record(messages: list[dict], **kwargs: object) -> str:
        rendered.append(messages)
        return apply_chat_template(messages, **kwargs)

    monkeypatch.setattr(chat_server.tokenizer, "apply_chat_template", record)
    parts = [{"type": "text", "text": "t5"}, {"type": "text", "text": "t6"}]
    messages = [
        {"role": "developer", "content": parts},
        {"role": "system", "content": parts},
        {"role": "user", "content": parts},
        {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "t7"}, *parts],
        },
        {"role": "tool", "content": parts, "tool_call_id": "call_0"},
        {"role": "function", "content": parts, "name": "f"},
        {"role": "user", "content": "t9"},
    ]
    ((status, body),) = _post_all(
        chat_server, [{"model": "m", "messages": messages, "max_tokens": 2}]
    )
    assert status == 200, body
    assert rendered == [
        [
            {"role": "developer", "content": "t5 t6"},
            {"role": "system", "content": "t5 t6"},
            {"role": "user", "content": "t5 t6"},
            {"role": "assistant", "content": "t5 t6", "reasoning_content": "t7"},
            {"role": "tool", "content": "t5 t6", "tool_call_id": "call_0"},
            {"role": "function", "content": "t5 t6", "name": "f"},
            {"role": "user", "content": "t9"},
        ]
    ]


def test_stream_with_text_parts(
    chat_server: ChatTestManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming requests flatten text parts for the template as non-streaming ones do."""
    rendered: list[list[dict]] = []
    apply_chat_template = chat_server.tokenizer.apply_chat_template

    def record(messages: list[dict], **kwargs: object) -> str:
        rendered.append(messages)
        return apply_chat_template(messages, **kwargs)

    monkeypatch.setattr(chat_server.tokenizer, "apply_chat_template", record)
    parts = [{"type": "text", "text": "t5"}, {"type": "text", "text": "t6"}]
    status, content_type, body = _post_stream(
        chat_server,
        {
            "model": "m",
            "messages": [{"role": "user", "content": parts}],
            "max_tokens": 2,
            "stream": True,
        },
    )
    assert (status, content_type) == (200, "text/event-stream"), body
    chunks = _stream_chunks(body)
    content = "".join(
        choice["delta"].get("content") or "" for chunk in chunks for choice in chunk["choices"]
    )
    assert content == "t8"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert rendered == [[{"role": "user", "content": "t5 t6"}]]


def test_stream_context_length_error_precedes_the_stream(chat_server: ChatTestManager) -> None:
    """A streaming request that exceeds the context gets SGLang's JSON 400 before any chunk."""
    limit = chat_server.max_req_input_len
    too_long = " ".join(["t8"] * limit)
    status, content_type, body = _post_stream(
        chat_server,
        {"model": "m", "messages": [{"role": "user", "content": too_long}], "stream": True},
    )
    assert (status, content_type) == (400, "application/json"), body
    assert json.loads(body) == {
        "object": "error",
        "message": (
            f"Input length ({limit + 1} tokens) exceeds the maximum allowed length "
            f"({limit} tokens). This model's maximum context length is {limit} tokens on this "
            "server. Use a shorter input or enable --allow-auto-truncate."
        ),
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }
    assert not chat_server.rid_to_state


def test_request_chat_template_requires_trust(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request-supplied chat_template is refused unless the server trusts it."""
    template = "{%- for message in messages %}{{ message['content'] }}{%- endfor %}"
    parts = [{"type": "text", "text": "t5"}, {"type": "text", "text": "t6"}]
    payload = {
        "model": "m",
        "messages": [{"role": "user", "content": parts}],
        "max_tokens": 2,
        "chat_template_kwargs": {"chat_template": template},
    }
    ((status, error),) = _post_all(_chat_manager(tiny_checkpoint, monkeypatch), [payload])
    assert status == 400
    assert error["message"] == (
        "Request-supplied chat_template is not allowed. Start the server "
        "with --trust-request-chat-template to permit it."
    )

    manager = _chat_manager(tiny_checkpoint, monkeypatch, trust_request_chat_template=True)
    rendered: list[str] = []
    apply_chat_template = manager.tokenizer.apply_chat_template

    def record(messages: list[dict], **kwargs: object) -> str:
        prompt = apply_chat_template(messages, **kwargs)
        rendered.append(prompt)
        return prompt

    monkeypatch.setattr(manager.tokenizer, "apply_chat_template", record)
    ((status, body),) = _post_all(manager, [payload])
    assert status == 200, body
    # The server template's string content format still applies to the request template.
    assert rendered == ["t5 t6"]


def test_chat_template_with_content_loop_receives_parts(
    chat_server: ChatTestManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A template that iterates message content receives the text parts as a list."""
    chat_server.tokenizer.chat_template = (
        "{%- for message in messages %}{{ message['role'] }} "
        "{%- for part in message['content'] %} {{ part['text'] }}{%- endfor %} "
        "{%- endfor %}"
    )
    # The handlers detect the template's content format when they are created.
    _set_serving_handlers(chat_server, monkeypatch)
    rendered: list[str] = []
    apply_chat_template = chat_server.tokenizer.apply_chat_template

    def record(messages: list[dict], **kwargs: object) -> str:
        prompt = apply_chat_template(messages, **kwargs)
        rendered.append(prompt)
        return prompt

    monkeypatch.setattr(chat_server.tokenizer, "apply_chat_template", record)
    parts = [{"type": "text", "text": "t5"}, {"type": "text", "text": "t6"}]
    ((status, body),) = _post_all(
        chat_server,
        [{"model": "m", "messages": [{"role": "user", "content": parts}], "max_tokens": 2}],
    )
    assert status == 200, body
    assert rendered == ["user t5 t6"]


def test_prompt_without_room_returns_context_length_error(chat_server: ChatTestManager) -> None:
    """A prompt that fills the context returns SGLang's 400 with OpenAI's context-length wording."""
    limit = chat_server.max_req_input_len
    fits = " ".join(["t8"] * (limit - 1))
    too_long = " ".join(["t8"] * limit)
    results = _post_all(
        chat_server,
        [
            {"model": "m", "messages": [{"role": "user", "content": fits}]},
            {"model": "m", "messages": [{"role": "user", "content": too_long}]},
        ],
    )
    (status, body), (error_status, error) = results
    assert status == 200, body
    assert body["usage"] == {
        "prompt_tokens": limit,
        "completion_tokens": chat_server.max_req_len - limit,
        "total_tokens": chat_server.max_req_len,
        **NO_USAGE_DETAILS,
    }
    assert error_status == 400
    assert error == {
        "object": "error",
        "message": (
            f"Input length ({limit + 1} tokens) exceeds the maximum allowed length "
            f"({limit} tokens). This model's maximum context length is {limit} tokens on this "
            "server. Use a shorter input or enable --allow-auto-truncate."
        ),
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }
    assert not chat_server.rid_to_state


def test_chat_rejects_unsupported_options(chat_server: ChatTestManager) -> None:
    """Options loopsgl cannot honour fail with 400; parallel_tool_calls is accepted."""
    messages = [{"role": "user", "content": "t8"}]
    image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    payloads = [
        {"n": 2},
        {"logprobs": True, "top_logprobs": 100_000},
        {"presence_penalty": 1.0},
        {"frequency_penalty": 1.0},
        {"messages": [{"role": "user", "content": [image]}]},
        {"parallel_tool_calls": False, "max_tokens": 1},
    ]
    results = _post_all(
        chat_server, [{"model": "m", "messages": messages, **payload} for payload in payloads]
    )
    *errors, (status, body) = results
    assert [error_status for error_status, _ in errors] == [400] * 5
    assert [error["message"] for _, error in errors] == [
        "n > 1 is not supported.",
        "top_logprobs must be in [0, 64], got 100000.",
        "presence_penalty is not supported.",
        "frequency_penalty is not supported.",
        "Model only supports text input; received unsupported content type 'image_url'.",
    ]
    assert status == 200, body
    assert not chat_server.rid_to_state


def test_seed_reaches_the_sampling_params(
    chat_server: ChatTestManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """seed becomes sampling_seed on chat and completions, as in SGLang; sampling_seed on
    /generate; every request also carries a filler seed."""
    sent: list[TokenizedGenerateReqInput] = []
    send = chat_server._send_one_request

    async def record(obj: TokenizedGenerateReqInput) -> None:
        sent.append(obj)
        await send(obj)

    monkeypatch.setattr(chat_server, "_send_one_request", record)
    results = _post_all(
        chat_server,
        [
            {"model": "m", "messages": [{"role": "user", "content": "t8"}], "seed": 7},
            ("/v1/completions", {"model": "m", "prompt": "t8", "max_tokens": 2, "seed": -(2**63)}),
            (
                "/generate",
                {"input_ids": [8], "sampling_params": {"max_new_tokens": 2, "sampling_seed": 9}},
            ),
            ("/v1/completions", {"model": "m", "prompt": "t8", "max_tokens": 2}),
            ("/v1/completions", {"model": "m", "prompt": "t8", "seed": 2**63}),
        ],
    )
    assert [status for status, _ in results] == [200, 200, 200, 200, 400]
    assert results[-1][1]["message"].startswith("sampling_seed must be in [-2**63, 2**63 - 1]")
    assert [obj.sampling_params.sampling_seed for obj in sent] == [7, -(2**63), 9, None]
    assert all(obj.filler_seed is not None and 0 <= obj.filler_seed < 2**63 for obj in sent)
    assert not chat_server.rid_to_state


def test_chat_sends_the_rendered_prompt_as_token_ids(
    chat_server: ChatTestManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chat handler renders and tokenizes the prompt; the engine receives token IDs."""
    sent: list[GenerateReqInput] = []
    send_request = chat_server.send_request

    async def record(obj: GenerateReqInput) -> None:
        sent.append(obj)
        await send_request(obj)

    monkeypatch.setattr(chat_server, "send_request", record)
    messages = [{"role": "user", "content": "t8 t9"}]
    ((status, body),) = _post_all(
        chat_server, [{"model": "m", "messages": messages, "max_tokens": 2}]
    )
    assert status == 200, body
    (obj,) = sent
    assert obj.text is None
    assert obj.input_ids == chat_server.tokenizer.encode("user t8 t9 ")
    assert body["usage"]["prompt_tokens"] == len(obj.input_ids)


class ScriptedChatManager(NativeTestManager):
    """Reply with fixed text pieces, one loop-step count per piece, instead of generating."""

    pieces: tuple[str, ...] = ()

    async def _send_one_request(self, obj: TokenizedGenerateReqInput) -> None:
        state = self.rid_to_state[obj.uid]
        for count, piece in enumerate(self.pieces, start=1):
            finished = count == len(self.pieces)
            state.out_list.append(
                StrOutput(
                    uid=obj.uid,
                    incremental_output=piece,
                    finished=finished,
                    text="".join(self.pieces) if finished else None,
                    incremental_loop_steps=(
                        [count] * len(piece) if obj.sampling_params.return_loop_steps else None
                    ),
                    completion_tokens=count,
                    finish_reason={"type": "stop", "matched": 2} if finished else None,
                )
            )
        state.event.set()


def test_shell_turn_runs_through_the_chat_parsers(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shell gets parsed reasoning and content, each piece with its own loop steps."""
    monkeypatch.setattr(distributed_info, "_TP_INFO", DistributedInfo(0, 1))
    args = ServerArgs(
        model_path=str(tiny_checkpoint("ouro")),
        dtype=torch.bfloat16,
        tp_info=DistributedInfo(0, 1),
        reasoning_parser="nemotron_3",
    )
    manager = ScriptedChatManager(args)
    manager.tokenizer.chat_template = _CHAT_TEMPLATE
    manager.pieces = ("plan", "</think>", "\n\nanswer")
    serving_chat = http_server.ShellServingChat(manager)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "t8"}], stream=True)

    async def run() -> list[http_server.ShellDelta]:
        try:
            return [delta async for delta in http_server.shell_completion(serving_chat, request)]
        finally:
            await manager.close()

    deltas = asyncio.run(run())
    assert [(delta.kind, delta.text) for delta in deltas] == [
        ("reasoning_content", "plan"),
        ("content", "\n\nanswer"),
    ]
    assert [delta.loop_steps for delta in deltas] == [[1] * 4, [3] * 8]
    assert not manager.rid_to_state


def test_shell_turn_closed_early_aborts_its_request(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shell turn that stops before the reply finishes aborts the request."""
    monkeypatch.setattr(distributed_info, "_TP_INFO", DistributedInfo(0, 1))
    args = ServerArgs(
        model_path=str(tiny_checkpoint("ouro")),
        dtype=torch.bfloat16,
        tp_info=DistributedInfo(0, 1),
        reasoning_parser="nemotron_3",
    )
    manager = ScriptedChatManager(args)
    manager.tokenizer.chat_template = _CHAT_TEMPLATE
    serving_chat = http_server.ShellServingChat(manager)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "t8"}], stream=True)
    aborted: list[int] = []

    async def abort_request(uid: int) -> None:
        manager.rid_to_state.pop(uid, None)
        aborted.append(uid)

    async def unfinished_reply(obj: TokenizedGenerateReqInput) -> None:
        state = manager.rid_to_state[obj.uid]
        for piece in ("plan", " more"):
            state.out_list.append(
                StrOutput(
                    uid=obj.uid, incremental_output=piece, finished=False, completion_tokens=1
                )
            )
        state.event.set()

    monkeypatch.setattr(manager, "_send_one_request", unfinished_reply)
    monkeypatch.setattr(manager, "abort_request", abort_request)

    async def run() -> None:
        try:
            deltas = http_server.shell_completion(serving_chat, request)
            first = await deltas.__anext__()
            assert first.kind == "reasoning_content"
            await deltas.aclose()
            await asyncio.wait_for(asyncio.gather(*manager._abort_tasks), timeout=5)
        finally:
            await manager.close()

    asyncio.run(run())
    assert aborted == [0]
    assert not manager.rid_to_state


def _with_generation_config(checkpoint: Path, config: dict) -> Path:
    (checkpoint / "generation_config.json").write_text(json.dumps(config))
    return checkpoint


@pytest.mark.parametrize(
    ("sampling_defaults", "generation_config", "expected"),
    [
        ("model", None, {}),
        (
            "model",
            {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
            {"temperature": 1.0, "top_p": 0.95, "top_k": -1},
        ),
        (
            "model",
            {"temperature": 0.6, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.1},
            {"temperature": 0.6, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.1},
        ),
        ("openai", {"temperature": 0.6}, {}),
    ],
)
def test_default_sampling_params_follow_generation_config(
    tiny_checkpoint: Callable[[str], Path],
    sampling_defaults: str,
    generation_config: dict | None,
    expected: dict,
) -> None:
    """--sampling-defaults model reads generation_config.json; top_k 0 means no top-k limit."""
    checkpoint = tiny_checkpoint("ouro")
    if generation_config is not None:
        _with_generation_config(checkpoint, generation_config)
    args = ServerArgs(
        model_path=str(checkpoint),
        dtype=torch.bfloat16,
        tp_info=DistributedInfo(0, 1),
        sampling_defaults=sampling_defaults,
    )
    assert args.get_default_sampling_params() == expected


def test_chat_fills_unset_sampling_params_from_the_generation_config(
    tiny_checkpoint: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Request values win over the model's defaults, which win over SGLang's defaults."""
    monkeypatch.setattr(distributed_info, "_TP_INFO", DistributedInfo(0, 1))
    checkpoint = _with_generation_config(
        tiny_checkpoint("ouro"), {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.1}
    )
    args = ServerArgs(
        model_path=str(checkpoint), dtype=torch.bfloat16, tp_info=DistributedInfo(0, 1)
    )
    manager = ChatTestManager(args)
    manager.tokenizer.chat_template = _CHAT_TEMPLATE
    monkeypatch.setattr(http_server, "_GLOBAL_STATE", manager)
    _set_serving_handlers(manager, monkeypatch)
    sent: list[GenerateReqInput] = []
    send_request = manager.send_request

    async def record(obj: GenerateReqInput) -> None:
        sent.append(obj)
        await send_request(obj)

    monkeypatch.setattr(manager, "send_request", record)
    messages = [{"role": "user", "content": "t8"}]
    results = _post_all(
        manager,
        [
            {"messages": messages, "max_tokens": 1},
            {"messages": messages, "max_tokens": 1, "temperature": 0.3, "top_p": 0.5, "top_k": 4},
            {"messages": messages, "max_tokens": 1, "temperature": 0.0},
            ("/v1/completions", {"prompt": "t8", "max_tokens": 1}),
        ],
    )
    assert [status for status, _ in results] == [200, 200, 200, 200]
    # Completions keep SGLang's request defaults; only chat reads the generation config.
    # Temperature 0 is greedy (top_k 1) also with the model's top_p, as in SGLang.
    params = [
        (obj.sampling_params.temperature, obj.sampling_params.top_p, obj.sampling_params.top_k)
        for obj in sent
    ]
    assert params == [(1.0, 0.95, -1), (0.3, 0.5, 4), (1.0, 0.95, 1), (1.0, 1.0, -1)]
    assert [obj.sampling_params.is_greedy for obj in sent] == [False, False, True, False]


def test_request_validation_errors_return_400(chat_server: ChatTestManager) -> None:
    """Malformed requests return SGLang's 400 error body where FastAPI returns 422."""

    async def run() -> list[tuple[int, dict]]:
        results = []
        try:
            async with serve_app(http_server.app) as url, aiohttp.ClientSession() as session:
                for path, kwargs in (
                    ("/v1/chat/completions", {"json": {"model": "m", "prompt": "t8"}}),
                    ("/v1/chat/completions", {"json": {"messages": [], "temperature": -1}}),
                    ("/v1/completions", {"json": {"prompt": "t8", "max_tokens": 0}}),
                    ("/v1/completions", {"data": "prompt=t8"}),
                ):
                    async with session.post(url + path, **kwargs) as response:
                        results.append((response.status, await response.json()))
        finally:
            await chat_server.close()
        return results

    results = asyncio.run(run())
    assert [status for status, _ in results] == [400] * 4
    for _, body in results:
        assert set(body) == {"object", "message", "type", "param", "code"}
        assert (body["object"], body["type"], body["param"], body["code"]) == (
            "error",
            "Bad Request",
            None,
            400,
        )
    assert "'loc': ('body', 'messages')" in results[0][1]["message"]
    assert "'loc': ('body', 'temperature')" in results[1][1]["message"]
    assert "max_tokens must be positive" in results[2][1]["message"]
    assert "Unsupported Media Type" in results[3][1]["message"]
    assert not chat_server.rid_to_state


def test_request_validation_errors_use_the_error_envelope() -> None:
    from fastapi.exceptions import RequestValidationError

    error = RequestValidationError(
        errors=[{"loc": ("body", "messages"), "msg": "bad", "type": "x"}]
    )
    request = SimpleNamespace(url=SimpleNamespace(path="/v1/chat/completions"))
    response = asyncio.run(http_server.validation_exception_handler(request, error))
    assert response.status_code == 400
    assert "message" in json.loads(bytes(response.body))
