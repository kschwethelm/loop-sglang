# Adapted from SGLang v1.0.1: python/sglang/srt/parser/inkling_renderer.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the inkling spec, media parts, assistant prefixes for
# continue_final_message, and required and named tool_choice.

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from loopsgl.parser.inkling_tokenizer import (
    CONTENT_INVOKE_TOOL_JSON,
    INKLING_SPECIAL_TOKEN_IDS,
    MESSAGE_MODEL,
)

INKLING_DEFAULT_REASONING_EFFORT = 0.9

# The TMLv0 tool-call header a checkpoint writes, between <|message_model|> and
# <|content_invoke_tool_json|>: "tool_name" writes the tool's name; "independent" writes the
# assistant message's own name (empty for an unnamed assistant); "drop_name" drops assistant
# message names, so every header is empty.
TOOL_CALL_AUTHOR_NAME_MODES = ("tool_name", "independent", "drop_name")

TML_RENDERERS_INSTALL_HINT = (
    "Serving Inkling requires the `tml-renderers` package (TML's reference "
    "TMLv0 renderer/parser; wheels for Linux), which needs PyTorch >= 2.11."
)

_TEXT_PART_TYPES = frozenset({None, "text", "input_text"})

# Inkling2 checkpoints keep these native audio IDs as unused reserved tokens.
_UNUSED_SPECIALS = ("content_audio_input", "audio", "audio_end")


@functools.cache
def load_tml_renderers() -> SimpleNamespace:
    try:
        from tml_renderers import chat, tokenizers, v0
    except ImportError as exc:
        raise ImportError(TML_RENDERERS_INSTALL_HINT) from exc
    tokenizer = tokenizers.H200kBaseChatTokenizer()
    return SimpleNamespace(
        chat=chat,
        v0=v0,
        tokenizer=tokenizer,
        renderer=v0.Renderer(tokenizer),
        unused_special_ids=frozenset(tokenizer.encode_special(name) for name in _UNUSED_SPECIALS),
    )


_TOKENIZER_PROBE = "Hello, 世界! def f(x): return x**2\n\t  naïve 👩‍🚀 12345678901"


def check_served_tokenizer(tokenizer: Any) -> None:
    # Prompts and outputs use tml-renderers' tokenizer, while the scheduler matches
    # stop strings and detokenizes with the served one; they must agree.
    tml = load_tml_renderers()
    mismatched = []
    for token in INKLING_SPECIAL_TOKEN_IDS:
        token_id = tml.tokenizer.encode_special(token[2:-2])
        if token_id not in tml.unused_special_ids and tokenizer.encode(
            token, add_special_tokens=False
        ) != [token_id]:
            mismatched.append(token)
    if tokenizer.encode(_TOKENIZER_PROBE, add_special_tokens=False) != list(
        tml.tokenizer.encode_ordinary(_TOKENIZER_PROBE)
    ):
        mismatched.append("ordinary text")
    if mismatched:
        raise ValueError(
            "The served tokenizer disagrees with tml-renderers' "
            f"{type(tml.tokenizer).__name__} on {', '.join(mismatched)}; "
            "Inkling prompts and outputs would be misencoded."
        )


def render_inkling_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    parallel_tool_calls: bool = True,
    reasoning_effort: float | None = None,
    tool_call_author_name_mode: str = "tool_name",
) -> list[int]:
    """Inkling samples its own assistant header.
    The tool-choice instruction joins the first system message."""
    check_tool_call_author_name_mode(tool_call_author_name_mode)
    if tool_call_author_name_mode == "drop_name":
        messages = _drop_assistant_names(messages)
    tml = load_tml_renderers()
    chat_messages = _to_chat_messages(messages)
    effort = INKLING_DEFAULT_REASONING_EFFORT if reasoning_effort is None else reasoning_effort
    chat_messages.insert(
        _leading_system_count(chat_messages),
        _thinking_effort_message(tml=tml, effort=effort),
    )
    if tools:
        instruction = _tool_choice_instruction(parallel_tool_calls=parallel_tool_calls)
        if instruction is not None:
            chat_messages[0] = _with_appended_text(message=chat_messages[0], text=instruction)
    native = [
        message
        for chat_message in tml.chat.OpenAIMessage.from_openai_chat_dicts(
            chat_messages, tools=tools
        )
        for message in chat_message.to_messages()
    ]
    if tool_call_author_name_mode == "tool_name":
        spans, _parser = tml.renderer.render_for_completion(native)
        return _spans_to_input_ids(spans, tml)
    # tml-renderers only writes tool_name headers and refuses any other author name on a
    # tool call, so render the calls unnamed, then write each call's own author name.
    native, header_names = _unname_tool_calls(native, tml.chat)
    spans, _parser = tml.renderer.render_for_completion(native)
    return _write_tool_call_header_names(
        _spans_to_input_ids(spans, tml), tml.tokenizer, header_names
    )


def check_tool_call_author_name_mode(mode: str) -> None:
    if mode not in TOOL_CALL_AUTHOR_NAME_MODES:
        raise ValueError(
            f"tool_call_author_name_mode must be one of {TOOL_CALL_AUTHOR_NAME_MODES}, got {mode!r}"
        )


def _drop_assistant_names(
    messages: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [
        (
            {key: value for key, value in message.items() if key != "name"}
            if message.get("role") == "assistant"
            else message
        )
        for message in messages
    ]


def _unname_tool_calls(native: list[Any], chat: Any) -> tuple[list[Any], list[str]]:
    """Clear the author name of each tool-call message; return the names, in call order."""
    out, names = [], []
    for message in native:
        if isinstance(message.content, chat.InvokeTool):
            names.append(message.author.name or "")
            message = message.copy()
            message.author = chat.Author(message.author.kind, None)
        out.append(message)
    return out, names


def _write_tool_call_header_names(
    input_ids: list[int], tokenizer: Any, names: Sequence[str]
) -> list[int]:
    """Replace the name in each <|message_model|>NAME<|content_invoke_tool_json|> header,
    in order, with ``names``."""
    message_model = tokenizer.encode_special(_special_name(MESSAGE_MODEL))
    invoke_json = tokenizer.encode_special(_special_name(CONTENT_INVOKE_TOOL_JSON))
    out: list[int] = []
    remaining = iter(names)
    for token_id in input_ids:
        if token_id == invoke_json:
            start = len(out)
            while start > 0 and not tokenizer.is_special_token(out[start - 1]):
                start -= 1
            if start == 0 or out[start - 1] != message_model:
                raise ValueError("A rendered tool call has no <|message_model|> header")
            name = next(remaining, None)
            if name is None:
                raise ValueError("More rendered tool calls than tool-call messages")
            out[start:] = tokenizer.encode_ordinary(name) if name else []
        out.append(token_id)
    if next(remaining, None) is not None:
        raise ValueError("Fewer rendered tool calls than tool-call messages")
    return out


def _to_chat_messages(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    chat_messages = []
    for message in messages:
        chat_message = {key: value for key, value in message.items() if value is not None}
        if chat_message.get("role") == "developer":
            chat_message["role"] = "system"
        if chat_message.get("role") != "assistant" or not chat_message.get("reasoning_content"):
            chat_message.pop("reasoning_content", None)
        # The library resolves a tool author from tool_call_id only when name is absent.
        if chat_message.get("name") == "":
            del chat_message["name"]
        content = chat_message.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
            chat_message["content"] = [_to_chat_part(part) for part in content]
        chat_messages.append(chat_message)
    return chat_messages


def _to_chat_part(part: Any) -> dict[str, Any]:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    if not isinstance(part, Mapping):
        raise TypeError(f"content part must be mapping, got {type(part).__name__}")
    part_type = part.get("type")
    if part_type in _TEXT_PART_TYPES:
        return {"type": "text", "text": part.get("text") or ""}
    raise ValueError(f"unsupported content part type: {part_type!r}")


def _leading_system_count(messages: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    while count < len(messages) and messages[count].get("role") == "system":
        count += 1
    return count


def _thinking_effort_message(*, tml: SimpleNamespace, effort: float) -> dict[str, Any]:
    if not math.isfinite(effort) or not 0.0 <= effort <= 1.0:
        raise ValueError(f"Inkling reasoning effort must be in [0, 1], got {effort}")
    # The library owns the effort quantization; take its directive text, between
    # the two header tokens and end_message, so a tool-choice instruction can join it.
    spans, _parser = tml.renderer.render_for_completion_with_effort([], effort)
    directive_ids = [token for wrapped in spans for token in wrapped.span.tokens]
    return {"role": "system", "content": tml.tokenizer.decode(directive_ids[2:-1])}


def _tool_choice_instruction(*, parallel_tool_calls: bool) -> str | None:
    if parallel_tool_calls:
        return None
    return "If you call a function, call at most one function in your next response."


def _with_appended_text(*, message: Mapping[str, Any], text: str) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, str) and content:
        content = f"{content}\n\n{text}"
    elif content is None or isinstance(content, str):
        content = text
    else:
        content = [*content, {"type": "text", "text": text}]
    return {**message, "content": content}


def _spans_to_input_ids(spans: Sequence[Any], tml: SimpleNamespace) -> list[int]:
    input_ids: list[int] = []
    for wrapped in spans:
        span = wrapped.span
        if isinstance(span, tml.chat.EncodedTextTokenSpan):
            input_ids.extend(span.tokens)
        else:
            raise ValueError(f"unexpected TMLv0 span in Inkling prompt: {type(span).__name__}")
    return input_ids


def _special_name(token: str) -> str:
    return token.removeprefix("<|").removesuffix("|>")
