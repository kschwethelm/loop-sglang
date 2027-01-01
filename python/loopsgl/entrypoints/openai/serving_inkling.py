# Adapted from SGLang v1.0.1: python/sglang/srt/entrypoints/openai/serving_inkling.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the inkling spec and tool-call parser, the Responses API,
# continue_final_message, required and named tool_choice and the
# SGLANG_INKLING_DEFAULT_REASONING_EFFORT variable (--default-chat-template-kwargs sets the
# default effort).
"""Inkling serving glue: prompt rendering and token-level output parsing for the
Chat Completions API."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Optional

from loopsgl.entrypoints.openai.chat_encoding_adapters import token_output_sse_chunks
from loopsgl.entrypoints.openai.protocol import ChatCompletionRequest, FunctionResponse, ToolCall
from loopsgl.function_call.core_types import ToolCallItem
from loopsgl.parser.inkling_output import InklingOutputDelta, InklingOutputParser, InklingToolCall
from loopsgl.parser.inkling_renderer import (
    INKLING_DEFAULT_REASONING_EFFORT,
    check_served_tokenizer,
    check_tool_call_author_name_mode,
    render_inkling_messages,
)

if TYPE_CHECKING:
    from loopsgl.entrypoints.openai.chat_encoding_adapters import ChatOutputHooks

logger = logging.getLogger(__name__)


class InklingChatEncodingAdapter:
    def __init__(
        self,
        *,
        tokenizer: Any,
        reasoning_parser: str | None,
        tool_call_parser: str | None,
        chat_hooks: ChatOutputHooks,
        tool_call_author_name_mode: str = "tool_name",
    ) -> None:
        check_served_tokenizer(tokenizer)
        check_tool_call_author_name_mode(tool_call_author_name_mode)
        self._tool_call_author_name_mode = tool_call_author_name_mode
        logger.info("Inkling2 tool-call header mode: %s", tool_call_author_name_mode)
        reasoning_is_token = reasoning_parser == "inkling"
        tool_call_is_token = tool_call_parser == "inkling2"
        self._token_output = reasoning_is_token or tool_call_is_token
        if self._token_output and not (
            (reasoning_parser is None or reasoning_is_token)
            and (tool_call_parser is None or tool_call_is_token)
        ):
            raise ValueError(
                "Inkling token parsing requires --reasoning-parser inkling and "
                "--tool-call-parser inkling2 "
                f"(or unset), got {reasoning_parser!r} and {tool_call_parser!r}"
            )
        self._separate_reasoning = bool(reasoning_parser)
        self._hooks = chat_hooks

    @property
    def output(self) -> Optional[InklingChatEncodingAdapter]:
        return self if self._token_output else None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: list[dict] | None,
    ) -> list[int]:
        reasoning_effort = parse_reasoning_effort(request.reasoning_effort)
        if reasoning_effort is None:
            reasoning_effort = INKLING_DEFAULT_REASONING_EFFORT
        return render_inkling_messages(
            messages,
            tools=tools,
            parallel_tool_calls=request.parallel_tool_calls,
            reasoning_effort=reasoning_effort,
            tool_call_author_name_mode=self._tool_call_author_name_mode,
        )

    def parse_chat_response(
        self,
        *,
        request: ChatCompletionRequest,
        output_ids: list[int],
        finish_reason: dict[str, Any],
    ) -> tuple[str | None, str, list[ToolCall] | None, dict[str, Any]]:
        parsed = _finish(
            parser=self._new_output_parser(request),
            token_ids=output_ids,
            finish_reason=finish_reason,
            keep_matched_stop=request.no_stop_trim,
        )
        if not parsed.tool_calls:
            return parsed.reasoning or None, parsed.content, None, finish_reason
        history_tool_calls_cnt = self._hooks.history_tool_calls_count(request)
        tool_calls = [self._tool_call(call, history_tool_calls_cnt) for call in parsed.tool_calls]
        if finish_reason["type"] == "stop":
            finish_reason = {**finish_reason, "type": "tool_calls", "matched": None}
        return parsed.reasoning or None, parsed.content, tool_calls, finish_reason

    def stream_chat_chunks(
        self,
        *,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        parser_dict: dict[int, InklingOutputParser],
        has_tool_calls: dict[int, bool],
        finish_reason_type: str | None,
        choice_logprobs: dict[str, Any] | None,
        usage: dict[str, Any] | None,
    ) -> list[str]:
        if index not in parser_dict:
            parser_dict[index] = self._new_output_parser(request)
        parser = parser_dict[index]
        # Global context: replies carry only the ids generated since the previous one.
        new_output_ids = content["output_ids"]
        if finish_reason_type is None:
            delta = parser.feed(new_output_ids)
        else:
            delta = _finish(
                parser=parser,
                token_ids=new_output_ids,
                finish_reason=content["meta_info"]["finish_reason"],
                keep_matched_stop=request.no_stop_trim,
            )

        history_tool_calls_cnt = self._hooks.history_tool_calls_count(request)
        if delta.tool_calls:
            has_tool_calls[index] = True
        return token_output_sse_chunks(
            chunk_id=content["meta_info"]["id"],
            created=created,
            model=request.model,
            index=index,
            usage=usage,
            logprobs=choice_logprobs,
            reasoning=delta.reasoning,
            content=delta.content,
            tool_calls=[self._tool_call(call, history_tool_calls_cnt) for call in delta.tool_calls],
        )

    def _new_output_parser(self, request: ChatCompletionRequest) -> InklingOutputParser:
        return InklingOutputParser(
            separate_reasoning=self._separate_reasoning and request.separate_reasoning,
            parse_tool_calls=self._hooks.tool_call_parsing_active(request),
            stream_reasoning=request.stream_reasoning,
        )

    def _tool_call(self, call: InklingToolCall, history_tool_calls_cnt: int) -> ToolCall:
        call_item = ToolCallItem(tool_index=call.index, name=call.name, parameters=call.arguments)
        return ToolCall(
            id=self._hooks.tool_call_id(call_item, history_tool_calls_cnt),
            index=call.index,
            function=FunctionResponse(name=call.name, arguments=call.arguments),
        )


def _finish(
    *,
    parser: InklingOutputParser,
    token_ids: list[int],
    finish_reason: dict[str, Any],
    keep_matched_stop: bool,
) -> InklingOutputDelta:
    if finish_reason["type"] == "abort":
        return parser.abort(token_ids)
    return parser.finish(
        token_ids,
        matched_stop=finish_reason.get("matched"),
        keep_matched_stop=keep_matched_stop,
    )


def parse_reasoning_effort(
    value: str | float | None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Inkling reasoning_effort must not be a boolean")
    if isinstance(value, (int, float)):
        parsed = float(value)
        if not math.isfinite(parsed) or not 0.0 <= parsed <= 0.99:
            raise ValueError("Inkling reasoning_effort must be in [0.0, 0.99]")
        return parsed
    _EFFORT_MAP = {
        "none": 0.0,
        "minimal": 0.1,
        "low": 0.2,
        "medium": 0.7,
        "high": 0.9,
        "xhigh": 0.99,
        "max": 0.99,
    }
    if value in _EFFORT_MAP:
        return _EFFORT_MAP[value]
    try:
        parsed = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid Inkling reasoning_effort: {value!r}") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 0.99:
        raise ValueError("Inkling reasoning_effort must be in [0.0, 0.99]")
    return parsed
