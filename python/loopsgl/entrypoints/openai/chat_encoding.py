# Adapted from SGLang v1.0.1: python/sglang/srt/entrypoints/openai/chat_encoding.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every spec except inkling2, the spec properties that the Responses and
# Messages APIs query, and encode_simple_chat for offline tools.
"""Single home for the chat-encoding dispatch.

Which encoder turns chat messages into prompt tokens is a property of the
model, so the serving path and offline tools (benchmarks, evals) must resolve
it here instead of re-deriving it from model architectures themselves.
"""

from __future__ import annotations

from typing import Any, Optional

INKLING2_ARCHS = (
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
)


def resolve_chat_encoding_spec(*, hf_config: Any) -> Optional[str]:
    """Return the chat encoding spec for a model.

    None means the default path (HF chat template); any non-None spec also owns
    reasoning-history rendering.
    """
    architectures = hf_config.architectures
    arch = architectures[0] if architectures else ""

    # Inkling framing is token ids: rendered as text, message content that spells a
    # control token would become one. Render input_ids directly via the Inkling renderer
    # (serving_chat._encode_messages).
    if arch in INKLING2_ARCHS:
        return "inkling2"
    return None
