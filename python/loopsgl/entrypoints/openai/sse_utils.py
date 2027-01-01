# Adapted from SGLang main (commit 833eee7): python/sglang/srt/entrypoints/openai/sse_utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: msgspec structs (the chunk is built as a dict with the same keys),
# per-choice usage, internal content and the omission of a null reasoning_content.
"""SSE chunk building utilities for OpenAI chat completions streaming."""

from __future__ import annotations

import json
from typing import Any, Optional, Union


def build_sse_content(
    chunk_id: str,
    created: int,
    model: str,
    index: int,
    role: Optional[str] = None,
    content: Optional[str] = None,
    reasoning_content: Optional[str] = None,
    finish_reason: Optional[str] = None,
    logprobs: Optional[dict] = None,
    matched_stop: Union[None, int, str] = None,
    usage: Optional[dict] = None,
) -> str:
    """Build an SSE chunk string for content/reasoning updates.

    Args:
        chunk_id: Request ID for this chunk
        created: Unix timestamp
        model: Model name
        index: Choice index
        role: Message role (usually "assistant")
        content: Text content delta
        reasoning_content: Reasoning/thinking content delta
        finish_reason: Finish reason if done
        logprobs: Log probabilities if requested
        matched_stop: Stop token/string that was matched
        usage: Token usage statistics

    Returns:
        SSE-formatted string "data: {...}\\n\\n"
    """
    # OpenAI Python SDK's ChoiceDelta does not declare reasoning_content; it is
    # surfaced via pydantic `extra`, so a missing key makes
    # `data.reasoning_content` raise AttributeError on the client. It is
    # always serialized, as null when absent.
    delta: dict[str, Any] = {"reasoning_content": reasoning_content}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    # The finish_reason key has to appear on every frame.
    choice = {
        "index": index,
        "delta": delta,
        "logprobs": logprobs,
        "finish_reason": finish_reason,
        "matched_stop": matched_stop,
    }
    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [choice],
    }
    # The usage key is left out when it is None, as msgspec's omit_defaults does.
    if usage is not None:
        chunk["usage"] = usage
    return "data: " + json.dumps(chunk, ensure_ascii=False, separators=(",", ":")) + "\n\n"
