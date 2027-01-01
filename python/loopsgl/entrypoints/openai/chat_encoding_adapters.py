# Adapted from SGLang v1.0.1: python/sglang/srt/entrypoints/openai/chat_encoding_adapters.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every adapter except Inkling 2's, wire formats other than OpenAI's, the
# Responses and Messages APIs, native request encoders and text parsers, encoding backends,
# media, response formats rendered into prompts, uncounted prompt tokens and the
# selection of new ids from cumulative output ids. The structs are dataclasses.
"""Unregistered chat encoding specs retain the existing serving branches;
concrete adapters load only when selected."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol

if TYPE_CHECKING:
    from loopsgl.entrypoints.openai.protocol import ChatCompletionRequest, ToolCall
    from loopsgl.function_call.core_types import ToolCallItem


@dataclass(frozen=True, kw_only=True)
class ChatOutputHooks:
    """Chat-handler policies an adapter needs, bound to one handler."""

    tool_call_parsing_active: Callable[[ChatCompletionRequest], bool]
    history_tool_calls_count: Callable[[ChatCompletionRequest], int]
    tool_call_id: Callable[[ToolCallItem, int], str]


class ChatEncodingOutputAdapter(Protocol):
    def parse_chat_response(
        self,
        *,
        request: ChatCompletionRequest,
        output_ids: list[int],
        finish_reason: dict[str, Any],
    ) -> tuple[Optional[str], str, Optional[list[ToolCall]], dict[str, Any]]: ...

    def stream_chat_chunks(
        self,
        *,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        parser_dict: dict[int, Any],
        has_tool_calls: dict[int, bool],
        finish_reason_type: Optional[str],
        choice_logprobs: Optional[dict[str, Any]],
        usage: Optional[dict[str, Any]],
    ) -> list[str]: ...


class ChatEncodingAdapter(Protocol):
    @property
    def output(self) -> Optional[ChatEncodingOutputAdapter]:
        """None when the configured parsers leave output to the text parsers."""
        ...

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
    ) -> list[int]: ...


def token_output_sse_chunks(
    *,
    chunk_id: str,
    created: int,
    model: str,
    index: int,
    usage: Optional[dict[str, Any]],
    logprobs: Optional[dict[str, Any]],
    reasoning: str,
    content: str,
    tool_calls: list[ToolCall],
) -> list[str]:
    """One streamed step of a token-level output parser: a reasoning chunk, a content
    chunk, then one chunk per tool call; the step's logprobs ride on the first."""
    from loopsgl.entrypoints.openai.protocol import (
        ChatCompletionResponseStreamChoice,
        ChatCompletionStreamResponse,
        DeltaMessage,
    )
    from loopsgl.entrypoints.openai.sse_utils import build_sse_content

    fields = {
        "chunk_id": chunk_id,
        "created": created,
        "model": model,
        "index": index,
        "usage": usage,
    }
    chunks = []
    if reasoning:
        chunks.append(build_sse_content(reasoning_content=reasoning, logprobs=logprobs, **fields))
        logprobs = None
    if content:
        chunks.append(build_sse_content(content=content, logprobs=logprobs, **fields))
        logprobs = None
    for tool_call in tool_calls:
        chunk = ChatCompletionStreamResponse(
            id=chunk_id,
            created=created,
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=index,
                    delta=DeltaMessage(tool_calls=[tool_call]),
                    finish_reason=None,
                )
            ],
            model=model,
            usage=usage,
        )
        chunks.append(f"data: {chunk.model_dump_json()}\n\n")
    if logprobs is not None:
        chunks.append(build_sse_content(logprobs=logprobs, **fields))
    return chunks


@dataclass(frozen=True, kw_only=True)
class ChatEncodingAdapterContext:
    """Everything a builder may read; a builder takes only what its encoding needs."""

    chat_encoding_spec: str
    tokenizer: Any
    reasoning_parser: Optional[str]
    tool_call_parser: Optional[str]
    chat_hooks: ChatOutputHooks
    hf_config: Any
    inkling2_tool_call_author_name_mode: Optional[str] = None


def _build_inkling2(ctx: ChatEncodingAdapterContext) -> ChatEncodingAdapter:
    from loopsgl.entrypoints.openai.serving_inkling import InklingChatEncodingAdapter

    return InklingChatEncodingAdapter(
        tokenizer=ctx.tokenizer,
        reasoning_parser=ctx.reasoning_parser,
        tool_call_parser=ctx.tool_call_parser,
        chat_hooks=ctx.chat_hooks,
        tool_call_author_name_mode=_inkling_tool_call_author_name_mode(ctx),
    )


def _inkling_tool_call_author_name_mode(ctx: ChatEncodingAdapterContext) -> str:
    """--inkling2-tool-call-author-name-mode, else the checkpoint's
    config.json text_config.tool_call_author_name_mode, else "tool_name"."""
    if ctx.inkling2_tool_call_author_name_mode is not None:
        return ctx.inkling2_tool_call_author_name_mode
    text_config = getattr(ctx.hf_config, "text_config", ctx.hf_config)
    return getattr(text_config, "tool_call_author_name_mode", "tool_name")


_BUILDERS: dict[str, Callable[[ChatEncodingAdapterContext], ChatEncodingAdapter]] = {
    "inkling2": _build_inkling2,
}


def has_chat_encoding_adapter(chat_encoding_spec: Optional[str]) -> bool:
    return chat_encoding_spec in _BUILDERS


def build_chat_encoding_adapter(ctx: ChatEncodingAdapterContext) -> ChatEncodingAdapter:
    return _BUILDERS[ctx.chat_encoding_spec](ctx)
