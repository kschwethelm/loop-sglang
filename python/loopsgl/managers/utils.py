# Adapted from SGLang main (commit 833eee7): python/sglang/srt/managers/utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every helper except the request length limits, the prompt-length rejection
# and the input truncation; the dLLM block, reserved tokens and single-token reads in the length
# limits; the multimodal and block-bidirectional variants; and the last-token preservation that
# only encoder embedding models need.
# Global context: input IDs are a CPU tensor, and max_req_len arrives as the model runner's
# max_seq_len, which already is the minimum of the context length and the KV capacity.

from __future__ import annotations

from typing import Optional

import torch


def truncate_input_ids(input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
    """Head-truncate ``input_ids`` to ``max_len`` tokens."""
    return input_ids[:max_len]


def get_request_length_limits(max_req_len: int) -> tuple[int, int]:
    """(max_req_len, max_req_input_len): prompt + output cap, and the longest prompt (inclusive).

    The prompt leaves room for the first output token and SGLang's five-token margin.
    """
    max_req_input_len = max_req_len - 1 - 5
    return max_req_len, max_req_input_len


def get_context_length_sentence(max_tokens: int) -> str:
    """OpenAI's context-overflow sentence; clients match on it."""
    return f"This model's maximum context length is {max_tokens} tokens on this server."


def get_input_length_error(input_len: int, max_req_input_len: int) -> Optional[str]:
    """The rejection of a prompt over max_req_input_len, or None."""
    if input_len <= max_req_input_len:
        return None
    error_msg = (
        f"Input length ({input_len} tokens) exceeds the maximum allowed length "
        f"({max_req_input_len} tokens). "
        f"{get_context_length_sentence(max_req_input_len)} "
    )
    return f"{error_msg}Use a shorter input or enable --allow-auto-truncate."
