from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict
from http import HTTPStatus
from typing import Any, AsyncIterator, List, Literal, NamedTuple

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.completion import WordCompleter
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    model_validator,
)

from loopsgl.core import SamplingParams
from loopsgl.entrypoints.openai.protocol import (
    ChatCompletionMessageGenericParam,
    ChatCompletionMessageParam,
    ChatCompletionMessageUserParam,
    ChatCompletionRequest,
    CompletionRequest,
    ErrorResponse,
    FunctionResponse,
    ModelCard,
    ModelList,
    ToolCall,
)
from loopsgl.entrypoints.openai.serving_chat import OpenAIServingChat
from loopsgl.entrypoints.openai.serving_completions import OpenAIServingCompletion
from loopsgl.env import ENV
from loopsgl.managers.io_struct import (
    FlushCacheReqInput,
    GenerateReqInput,
    GetInternalStateReq,
)
from loopsgl.managers.tokenizer_manager import (
    TokenizerManager,
    extend_logprobs,
)
from loopsgl.server_args import ServerArgs
from loopsgl.utils import init_logger

from .engine import Engine
from .shell import ShellOutputFormatter, loop_step_legend

logger = init_logger(__name__, "FrontendAPI")

_GLOBAL_STATE = None


def get_global_state() -> TokenizerManager:
    global _GLOBAL_STATE
    assert _GLOBAL_STATE is not None, "Global state is not initialized"
    return _GLOBAL_STATE


class GenerateRequest(BaseModel):
    """Supported single-request SGLang native generation input."""

    model_config = ConfigDict(extra="forbid")
    text: StrictStr | None = None
    input_ids: list[StrictInt] | None = None
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    stream: StrictBool = False
    require_reasoning: StrictBool = False
    return_logprob: StrictBool = False
    logprob_start_len: StrictInt = -1
    top_logprobs_num: StrictInt = 0
    return_text_in_logprobs: StrictBool = False

    @model_validator(mode="after")
    def validate_input(self) -> GenerateRequest:
        if (self.text is None) == (self.input_ids is None):
            raise ValueError("Specify exactly one of text and input_ids.")
        if self.text == "":
            raise ValueError("Text prompts must be nonempty.")
        return self


async def stream_generate(
    state: TokenizerManager, uid: int, request: Request, return_text_in_logprobs: bool = False
) -> AsyncIterator[bytes]:
    req_state = state.rid_to_state[uid]
    text = ""
    logprobs: dict[str, list] = {}
    responses = state._wait_one_response(uid, request=request)
    try:
        async for ack in responses:
            text += ack.incremental_output
            if ack.finished and ack.text is not None:
                text = ack.text
            if req_state.return_logprob:
                tokenizer = state.tokenizer if return_text_in_logprobs else None
                extend_logprobs(logprobs, ack, req_state.top_logprobs_num, tokenizer)
            result = {
                "text": text,
                "meta_info": req_state.build_meta_info(str(uid), ack) | logprobs,
            }
            yield ("data: " + json.dumps(result, ensure_ascii=False) + "\n\n").encode()
        yield b"data: [DONE]\n\n"
    except Exception as exc:
        yield ("data: " + json.dumps({"error": {"message": str(exc)}}) + "\n\n").encode()
    finally:
        await responses.aclose()


async def stream_with_cancellation(
    state: TokenizerManager, generator: AsyncIterator[bytes], request: Request, uid: int
) -> AsyncIterator[bytes]:
    try:
        async for chunk in generator:
            # detect if the client has disconnected
            if await request.is_disconnected():
                logger.info("Client disconnected for user %s", uid)
                raise asyncio.CancelledError
            yield chunk
    except asyncio.CancelledError:
        asyncio.create_task(state.abort_request(uid))
        raise


# Adapted from SGLang v1.0.1: python/sglang/srt/entrypoints/http_server.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: the request goes straight to the tokenizer manager before the server listens,
# where SGLang posts it from a thread and reports an unhealthy server until it returns.
# The prompt is long, since models without prefill graphs compile their kernels for large batches
# on the first long prefill.
async def _execute_server_warmup(state: TokenizerManager) -> None:
    """Generate a few tokens, so kernels that compile on first use are built before serving.

    Added to SGLang's single request: a short sampled one, since FlashInfer compiles its sampling
    kernels.
    """
    tic = time.perf_counter()
    longest = min(1024, state.max_req_len // 2)
    requests: list[tuple[int, dict[str, Any]]] = [
        (longest, {"max_new_tokens": min(8, state.max_req_len - longest)}),
        (min(8, longest), {"temperature": 1.0, "top_p": 0.9}),
    ]
    for i, (prompt_len, overrides) in enumerate(requests):
        params = {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True, **overrides}
        uid = state.new_request()
        # Different tokens, so that no prompt reuses the prefix of another one.
        input_ids = [10 + i] * prompt_len
        await state.send_request(
            GenerateReqInput(uid=uid, input_ids=input_ids, sampling_params=SamplingParams(**params))
        )
        async with aclosing(state._wait_one_response(uid)) as responses:
            async for _ in responses:
                pass
    logger.info("Server warmup took %.1f s", time.perf_counter() - tic)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state = get_global_state()
        if not state.server_args.skip_server_warmup:
            # An error here stops uvicorn's startup, and with it the server.
            await _execute_server_warmup(state)
            # Freeze GC after server warmup so static objects skip future GC gen2 collection.
            await state.freeze_gc()
        logger.info("The server is fired up and ready to roll!")
        yield
    finally:
        # shutdown code here
        global _GLOBAL_STATE
        if _GLOBAL_STATE is not None:
            await _GLOBAL_STATE.close()


app = FastAPI(title="LoopSGL API Server", version="0.0.1", lifespan=lifespan)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    """Return frontend request validation errors without failing a worker."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# Adapted from SGLang main (commit 833eee7): python/sglang/srt/entrypoints/http_server.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: responses are FastAPI JSONResponse objects.
# Removed features: the /v1/messages, /v1/responses and /v1/systemone error formats and the
# chat error envelopes of custom chat encodings.
@app.exception_handler(HTTPException)
async def validation_exception_handler(request: Request, exc: HTTPException):
    """Enrich HTTP exception with status code and other details."""
    error = ErrorResponse(
        object="error",
        message=exc.detail,
        type=str(exc.status_code),
        code=exc.status_code,
    )
    return JSONResponse(content=error.model_dump(), status_code=exc.status_code)


# Custom exception handlers to change validation error status codes
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):  # noqa: F811
    """Override FastAPI's default 422 validation error with 400."""
    exc_str = str(exc)
    errors_str = str(exc.errors())

    if errors_str and errors_str != exc_str:
        message = f"{exc_str} {errors_str}"
    else:
        message = exc_str

    err = ErrorResponse(
        message=message,
        type=HTTPStatus.BAD_REQUEST.phrase,
        code=HTTPStatus.BAD_REQUEST.value,
    )

    return JSONResponse(
        status_code=400,
        content=err.model_dump(),
    )


async def validate_json_request(raw_request: Request):
    """Validate that the request content-type is application/json."""
    content_type = raw_request.headers.get("content-type", "").lower()
    media_type = content_type.split(";", maxsplit=1)[0]
    if media_type != "application/json":
        raise RequestValidationError(
            errors=[
                {
                    "loc": ["header", "content-type"],
                    "msg": "Unsupported Media Type: Only 'application/json' is allowed",
                    "type": "value_error",
                }
            ]
        )


@app.post("/generate", response_model=None)
async def generate(req: GenerateRequest, request: Request) -> JSONResponse | StreamingResponse:
    state = get_global_state()
    if req.input_ids is not None and any(
        token < 0 or token >= state.server_args.model_config.vocab_size for token in req.input_ids
    ):
        raise ValueError("input_ids must contain token IDs within the model vocabulary.")
    try:
        params = SamplingParams(**req.sampling_params)
    except TypeError as exc:
        raise ValueError(f"Unsupported sampling parameters: {exc}") from exc
    uid = state.new_request()
    await state.send_request(
        GenerateReqInput(
            uid=uid,
            text=req.text,
            input_ids=req.input_ids,
            sampling_params=params,
            require_reasoning=req.require_reasoning,
            return_logprob=req.return_logprob,
            logprob_start_len=req.logprob_start_len,
            top_logprobs_num=req.top_logprobs_num,
        )
    )
    if req.stream:
        return StreamingResponse(
            stream_with_cancellation(
                state,
                stream_generate(state, uid, request, req.return_text_in_logprobs),
                request,
                uid,
            ),
            media_type="text/event-stream",
        )

    req_state = state.rid_to_state[uid]
    logprobs: dict[str, list] = {}
    tokenizer = state.tokenizer if req.return_text_in_logprobs else None
    responses = state._wait_one_response(uid, request=request)
    try:
        async for ack in responses:
            if req.return_logprob:
                extend_logprobs(logprobs, ack, req.top_logprobs_num, tokenizer)
            if ack.finished:
                return JSONResponse(
                    {
                        "text": ack.text or "",
                        "meta_info": req_state.build_meta_info(str(uid), ack) | logprobs,
                    }
                )
    finally:
        await responses.aclose()
    raise RuntimeError("Generation ended without a completed response.")


@app.get("/health")
async def health() -> JSONResponse:
    state = get_global_state()
    try:
        state._raise_if_unavailable()
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": str(exc)})
    return JSONResponse({"status": "ok"})


@app.get("/server_info")
async def server_info() -> JSONResponse:
    state = get_global_state()
    info = await state.scheduler_request(GetInternalStateReq)
    server_args = {
        key: value for key, value in asdict(state.server_args).items() if not key.startswith("_")
    }
    server_args["dtype"] = str(state.server_args.dtype)
    return JSONResponse({**info, "server_args": server_args})


@app.post("/flush_cache")
async def flush_cache() -> JSONResponse:
    info = await get_global_state().scheduler_request(FlushCacheReqInput)
    return JSONResponse(info)


@app.api_route("/freeze_gc", methods=["GET", "POST"])
async def freeze_gc_async() -> Response:
    """
    See engine.freeze_gc for more details.
    """
    await get_global_state().freeze_gc()
    return Response(content="Garbage collection frozen.\n", status_code=200)


@app.api_route("/v1", methods=["GET", "POST", "HEAD", "OPTIONS"])
async def v1_root():
    return {"status": "ok"}


##### OpenAI-compatible API endpoints #####


@app.post("/v1/completions", dependencies=[Depends(validate_json_request)])
async def openai_v1_completions(request: CompletionRequest, raw_request: Request):
    """OpenAI-compatible text completion endpoint."""
    return await raw_request.app.state.openai_serving_completion.handle_request(
        request, raw_request
    )


@app.post("/v1/chat/completions", dependencies=[Depends(validate_json_request)])
async def openai_v1_chat_completions(request: ChatCompletionRequest, raw_request: Request):
    """OpenAI-compatible chat completion endpoint."""
    return await raw_request.app.state.openai_serving_chat.handle_request(request, raw_request)


@app.get("/v1/models")
async def available_models():
    state = get_global_state()
    return ModelList(
        data=[ModelCard(id=state.server_args.model_path, root=state.server_args.model_path)]
    )


class ShellServingChat(OpenAIServingChat):
    """Chat handler that also keeps the raw output and its loop steps for the shell."""

    def __init__(self, tokenizer_manager: TokenizerManager) -> None:
        super().__init__(tokenizer_manager)
        self.output_text = ""
        self.output_loop_steps: list[int | None] = []

    async def _generate_request(
        self, adapted_request: GenerateReqInput, raw_request: Request | None
    ) -> AsyncIterator[dict[str, Any]]:
        # Closing the inner generator runs its cleanup, which aborts an unfinished request.
        async with aclosing(super()._generate_request(adapted_request, raw_request)) as contents:
            async for content in contents:
                text = content["text"]
                steps = content["meta_info"].get("loop_steps")
                self.output_text += text
                self.output_loop_steps.extend([None] * len(text) if steps is None else steps)
                yield content


class ShellDelta(NamedTuple):
    """One piece of a streamed chat turn as the interactive terminal shows it."""

    kind: Literal["content", "reasoning_content", "tool_call"]
    text: str
    loop_steps: list[int | None] | None = None
    tool_call: dict[str, Any] | None = None


async def shell_completion(
    serving_chat: ShellServingChat, req: ChatCompletionRequest
) -> AsyncIterator[ShellDelta]:
    """Stream one chat turn through the chat handler for the interactive terminal.

    The parsers drop tags and whitespace from the raw output, so the loop steps of each
    content or reasoning piece are those of its next occurrence in the raw output.
    """
    error = serving_chat._validate_request(req)
    if error:
        raise ValueError(error)
    adapted_request, req = serving_chat._convert_to_internal_request(req)
    adapted_request.sampling_params.return_loop_steps = True
    serving_chat.output_text, serving_chat.output_loop_steps = "", []

    if not (serving_chat.reasoning_parser and req.separate_reasoning):
        # Without a reasoning parser, show the thinking block that the prompt opened.
        tokenizer = serving_chat.tokenizer_manager.tokenizer
        prompt_tail = tokenizer.decode(adapted_request.input_ids[-8:])
        _, opening_tag, suffix = prompt_tail.rpartition("<think>")
        if opening_tag and not suffix.strip():
            yield ShellDelta("content", opening_tag + suffix)

    cursor = 0
    # Closing the stream aborts the request when the turn ends early.
    async with aclosing(serving_chat._generate_chat_stream(adapted_request, req, None)) as stream:
        async for chunk in stream:
            payload = chunk.removeprefix("data: ").strip()
            if payload == "[DONE]":
                break
            data = json.loads(payload)
            if "error" in data:
                raise ValueError(data["error"]["message"])
            for choice in data["choices"]:
                delta = choice["delta"]
                for kind in ("reasoning_content", "content"):
                    text = delta.get(kind)
                    if not text:
                        continue
                    steps = None
                    start = serving_chat.output_text.find(text, cursor)
                    if start >= 0:
                        cursor = start + len(text)
                        steps = serving_chat.output_loop_steps[start:cursor]
                    yield ShellDelta(kind, text, steps)
                for tool_call in delta.get("tool_calls") or []:
                    function = tool_call["function"]
                    name = function.get("name")
                    header = f"\n[tool call: {name}] " if name else ""
                    yield ShellDelta(
                        "tool_call", header + function["arguments"], tool_call=tool_call
                    )


async def shell() -> None:
    commands = ["/exit", "/clear", "/colors"]
    completer = WordCompleter(commands)
    session = PromptSession("$ ", completer=completer)
    colors_enabled = "NO_COLOR" not in os.environ
    state = get_global_state()
    serving_chat = ShellServingChat(state)
    model_config = state.server_args.model_config
    # Each reply's first token reports the prompt depth, which shared KV allows above the decode depth.
    max_steps = max(model_config.loop_steps, model_config.prefill_loop_steps)

    try:
        if colors_enabled:
            print_formatted_text(loop_step_legend(max_steps))
            print("Use /colors to toggle colors.")
        history: List[ChatCompletionMessageParam] = []
        while True:
            cmd = (await session.prompt_async()).strip()
            if cmd == "":
                continue
            if cmd.startswith("/"):
                if cmd == "/exit":
                    return
                if cmd == "/clear":
                    history = []
                    continue
                if cmd == "/colors":
                    colors_enabled = not colors_enabled
                    if colors_enabled:
                        print_formatted_text(loop_step_legend(max_steps))
                    else:
                        print("Loop-step colors disabled.")
                    continue
                print(f"Unknown command: {cmd}. Available commands: {', '.join(commands)}")
                continue
            user_message = ChatCompletionMessageUserParam(role="user", content=cmd)
            req = ChatCompletionRequest(
                messages=history + [user_message],
                max_tokens=ENV.SHELL_MAX_TOKENS.value,
                top_k=ENV.SHELL_TOP_K.value,
                top_p=ENV.SHELL_TOP_P.value,
                temperature=ENV.SHELL_TEMPERATURE.value,
                stream=True,
            )
            formatter = ShellOutputFormatter(max_steps)

            def show(text: str, steps: list[int | None] | None, finished: bool = False) -> None:
                if colors_enabled:
                    print_formatted_text(
                        formatter.feed(text, steps, finished=finished), end="", flush=True
                    )
                else:
                    print(text, end="", flush=True)

            parts = {"content": "", "reasoning_content": ""}
            tool_calls: dict[int, ToolCall] = {}
            in_reasoning = False
            try:
                async with aclosing(shell_completion(serving_chat, req)) as deltas:
                    async for delta in deltas:
                        if delta.kind == "reasoning_content" and not in_reasoning:
                            show("<think>", None)
                            in_reasoning = True
                        elif delta.kind != "reasoning_content" and in_reasoning:
                            show("</think>", None)
                            in_reasoning = False
                        if delta.tool_call is not None:
                            index = delta.tool_call["index"]
                            function = delta.tool_call["function"]
                            if index not in tool_calls:
                                tool_calls[index] = ToolCall(
                                    id=delta.tool_call.get("id"),
                                    index=index,
                                    function=FunctionResponse(
                                        name=function.get("name"), arguments=""
                                    ),
                                )
                            tool_calls[index].function.arguments += function["arguments"]
                        else:
                            parts[delta.kind] += delta.text
                        show(delta.text, delta.loop_steps)
            except ValueError as exc:
                print_formatted_text(f"\nError: {exc}", flush=True)
                continue
            show("", None, finished=True)
            print("", flush=True)
            history.append(user_message)
            history.append(
                ChatCompletionMessageGenericParam(
                    role="assistant",
                    content=parts["content"],
                    reasoning_content=parts["reasoning_content"] or None,
                    tool_calls=list(tool_calls.values()) or None,
                )
            )
    except EOFError:
        # user pressed Ctrl-D
        pass
    finally:
        print("Exiting shell...")
        await asyncio.sleep(0.1)
        await get_global_state().close()


def _setup_and_run_http_server(
    server_args: ServerArgs, tokenizer_manager: TokenizerManager, run_shell: bool
) -> None:
    """
    Run the HTTP frontend or interactive shell with the shared tokenizer manager.

    Args:
        server_args: Server configuration (host/port, ZMQ IPC addresses, etc).
        tokenizer_manager: Shared runtime request manager connected to ready workers.
        run_shell: If True, run an interactive terminal shell instead of starting uvicorn.
    """

    global _GLOBAL_STATE

    if run_shell:
        assert not server_args.use_dummy_weight, "Shell mode does not support dummy weights."

    host = server_args.server_host
    port = server_args.server_port

    assert _GLOBAL_STATE is None, "Global state is already initialized"
    _GLOBAL_STATE = tokenizer_manager

    # Initialize OpenAI serving handlers
    app.state.openai_serving_completion = OpenAIServingCompletion(tokenizer_manager)
    app.state.openai_serving_chat = OpenAIServingChat(tokenizer_manager)

    if not run_shell:
        uvicorn.run(app, host=host, port=port)
    else:
        asyncio.run(shell())


def launch_server(server_args: ServerArgs, *, run_shell: bool = False) -> None:
    """Start inference workers and serve HTTP requests or the interactive shell."""
    engine = Engine(server_args=server_args)
    try:
        _setup_and_run_http_server(server_args, engine.tokenizer_manager, run_shell=run_shell)
    finally:
        engine.shutdown()
