# Adapted from SGLang main (commit 833eee7): python/sglang/srt/parser/reasoning_parser.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: detectors other than Nemotron3Detector, the token-ID hooks (except the one for
# the think end token) and answer frames that serve the grammar backend, the continue_final_message request wiring, and the request
# options of detectors that are not ported.

import inspect
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Type

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class StreamingParseResult:
    """Result of streaming incremental parsing."""

    def __init__(
        self,
        normal_text: Optional[str] = None,
        reasoning_text: Optional[str] = None,
    ):
        self.normal_text = normal_text or ""
        self.reasoning_text = reasoning_text or ""


class BaseReasoningFormatDetector:
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(
        self,
        think_start_token: str,
        think_end_token: str,
        think_excluded_tokens: Optional[List[str]] = None,
        force_reasoning: bool = False,
        stream_reasoning: bool = True,
        tool_start_token: Optional[str] = None,
        continue_final_message: bool = False,
        previous_content: str = "",
        thinks_internally: bool = False,
        reasoning_default: str = "always",
        force_nonempty_content: bool = False,
        tool_start_at_line_start: bool = False,
    ):
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        self.think_excluded_tokens = think_excluded_tokens
        self.tool_start_token = tool_start_token
        # Only a tool_start_token that begins a line interrupts reasoning, so
        # the model mentioning the tag mid-sentence does not end the block.
        self.tool_start_at_line_start = tool_start_at_line_start
        self.force_reasoning = force_reasoning
        self._in_reasoning = force_reasoning
        self.stream_reasoning = stream_reasoning
        self.thinks_internally = thinks_internally
        self.reasoning_default = reasoning_default

        self._buffer = ""
        self._streamed_reasoning_tail = ""
        self.stripped_think_start = False
        self.think_start_self_label = ""

        self._force_nonempty_content = force_nonempty_content
        self._accumulated_reasoning = ""

        self.continue_final_message = continue_final_message
        if self.continue_final_message:
            self.previous_content = previous_content
            self.previous_count = len(previous_content)
        else:
            self.previous_content = ""
            self.previous_count = 0

        if self.think_start_token in self.previous_content:
            self._in_reasoning = True
        if self.think_end_token in self.previous_content:
            self._in_reasoning = False

    @property
    def in_reasoning(self) -> bool:
        return self._in_reasoning

    def get_think_end_token_ids(self, tokenizer: "PreTrainedTokenizerBase") -> List[int]:
        return tokenizer.encode(self.think_end_token, add_special_tokens=False)

    def _maybe_apply_force_nonempty_content(
        self, ret: StreamingParseResult
    ) -> StreamingParseResult:
        if self._force_nonempty_content and not ret.normal_text:
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret

    def _find_tool_start(self, text: str, preceded_by: str = "") -> int:
        """Index of the first tool_start_token that interrupts reasoning, or -1.

        `preceded_by` is the character just before `text`, for a streaming
        buffer whose leading newline was already emitted as reasoning."""
        if not self.tool_start_token:
            return -1
        idx = text.find(self.tool_start_token)
        while idx != -1:
            prev = text[idx - 1] if idx > 0 else preceded_by
            # Nothing precedes the token at the absolute start of generation;
            # that counts as line start too.
            if not self.tool_start_at_line_start or prev in ("", "\n"):
                return idx
            idx = text.find(self.tool_start_token, idx + 1)
        return -1

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses reasoning sections in the provided text.
        Returns both reasoning content and normal text separately.
        """
        return self._maybe_apply_force_nonempty_content(self._detect_and_parse_impl(text))

    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:
        in_reasoning = self._in_reasoning or self.think_start_token in text

        if not in_reasoning:
            return StreamingParseResult(normal_text=text)

        # The text is considered to be in a reasoning block.
        think_start_text = self.think_start_token + self.think_start_self_label
        processed_text = text
        while processed_text.startswith(think_start_text):
            processed_text = processed_text[len(think_start_text) :]

        end_idx = processed_text.find(self.think_end_token)
        if self.think_end_token not in self.previous_content:
            # Check for tool_start_token interruption. A marker before the think end
            # still ends the block: streaming and the grammar cannot see that end yet.
            tool_idx = self._find_tool_start(processed_text)
            if tool_idx != -1 and (end_idx == -1 or tool_idx < end_idx):
                reasoning_text = processed_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = processed_text[tool_idx:]
                return StreamingParseResult(normal_text=normal_text, reasoning_text=reasoning_text)
            if end_idx == -1:
                # Assume reasoning was truncated before end token
                return StreamingParseResult(
                    reasoning_text=self._strip_partial_tool_start(processed_text)
                )

        # Extract reasoning content
        if end_idx != -1:
            splits = processed_text.split(self.think_end_token, maxsplit=1)
            reasoning_text = splits[0]
            normal_text = splits[1]

            return StreamingParseResult(normal_text=normal_text, reasoning_text=reasoning_text)
        else:
            # think_end_token is in self.previous_content for continue_final_message=True case
            return StreamingParseResult(normal_text=processed_text)

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        """
        Streaming incremental parsing for reasoning content.
        Handles partial reasoning tags and content.

        If stream_reasoning is False:
            Accumulates reasoning content until the end tag is found
        If stream_reasoning is True:
            Streams reasoning content as it arrives
        """
        ret = self._parse_streaming_increment_impl(new_text)
        if self._force_nonempty_content:
            if self._in_reasoning:
                self._accumulated_reasoning += ret.reasoning_text
            else:
                self._accumulated_reasoning = ""
        return ret

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        self._buffer += new_text
        current_text = self._buffer

        think_start_text = self.think_start_token + self.think_start_self_label

        # If the current text is a prefix of the think token, keep buffering
        tokens_to_check = [think_start_text, self.think_end_token]
        if self.tool_start_token:
            tokens_to_check.append(self.tool_start_token)
        if any(
            token.startswith(current_text) and token != current_text for token in tokens_to_check
        ):
            return StreamingParseResult()

        # Strip `<think>` token if present
        if not self.stripped_think_start and think_start_text in current_text:
            current_text = current_text.replace(think_start_text, "", 1)
            # Write back, or stream_reasoning=False carries the token into finish().
            self._buffer = current_text
            self.stripped_think_start = True
            self._in_reasoning = True

        end_idx = current_text.find(self.think_end_token) if self._in_reasoning else -1
        tool_idx = (
            self._find_tool_start(current_text, self._streamed_reasoning_tail)
            if self._in_reasoning
            else -1
        )

        # Handle end of reasoning block; an earlier tool_start_token ends it instead,
        # as it does when the two arrive in separate chunks.
        if end_idx != -1 and (tool_idx == -1 or end_idx < tool_idx):
            reasoning_text = current_text[:end_idx]

            self._buffer = ""
            self._in_reasoning = False
            normal_text = current_text[end_idx + len(self.think_end_token) :]

            return StreamingParseResult(normal_text=normal_text, reasoning_text=reasoning_text)

        # Continue with reasoning content
        if self._in_reasoning:
            # Check for tool_start_token interruption
            if tool_idx != -1:
                reasoning_text = current_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = current_text[tool_idx:]
                self._buffer = ""
                self._in_reasoning = False
                return StreamingParseResult(normal_text=normal_text, reasoning_text=reasoning_text)
            if self.stream_reasoning:
                # Minus any trailing slice that could be a token split across chunks.
                holdback_tokens = [self.think_end_token]
                if self.tool_start_token:
                    holdback_tokens.append(self.tool_start_token)
                if not self.stripped_think_start:
                    # force_reasoning never saw the opening token; it can still split.
                    holdback_tokens.append(think_start_text)
                holdback = max(
                    self._ends_with_partial_token(current_text, token) for token in holdback_tokens
                )
                self._buffer = current_text[len(current_text) - holdback :]
                reasoning_text = current_text[: len(current_text) - holdback]
                if reasoning_text:
                    self._streamed_reasoning_tail = reasoning_text[-1]
                return StreamingParseResult(reasoning_text=reasoning_text)
            else:
                return StreamingParseResult()

        # If we're not in a reasoning block return as normal text
        if not self._in_reasoning:
            self._buffer = ""
            return StreamingParseResult(normal_text=current_text)

        return StreamingParseResult()

    def _strip_leading_think_start(self, text: str) -> str:
        think_start_text = self.think_start_token + self.think_start_self_label
        if text.startswith(think_start_text):
            return text[len(think_start_text) :]
        return text

    @staticmethod
    def _ends_with_partial_token(buffer: str, token: str) -> int:
        """Length of the longest trailing slice of `buffer` that is a strict prefix
        of `token`. Longest, so a token whose prefix repeats inside itself does not
        get cut short and leak the rest of the marker."""
        for i in range(min(len(buffer), len(token) - 1), 0, -1):
            if token.startswith(buffer[-i:]):
                return i
        return 0

    def _strip_partial_tool_start(self, text: str, preceded_by: str = "") -> str:
        """Drop a trailing partial tool-start token that begins a line: generation
        ended mid-tag, and flushing the fragment as reasoning would surface raw
        markup to the client. `preceded_by` is as in `_find_tool_start`."""
        if not self.tool_start_at_line_start or not text:
            return text
        n = self._ends_with_partial_token(text, self.tool_start_token or "")
        if n == 0:
            return text
        start = len(text) - n
        prev = text[start - 1] if start > 0 else preceded_by
        if prev in ("", "\n"):
            return text[:start]
        return text

    def finish(self) -> StreamingParseResult:
        """Flush reasoning still buffered when the stream ends before the end token
        (e.g. max_tokens cut it short), instead of dropping it: the whole block under
        stream_reasoning=False, the held-back token suffix under stream_reasoning=True.
        force_nonempty_content emits it as normal_text, else as reasoning_text."""
        if not self._in_reasoning:
            # Same as the reasoning-side flush below: a held-back slice that never
            # became a token is content.
            leftover = self._buffer
            self._buffer = ""
            return StreamingParseResult(normal_text=leftover)

        # Defensive: subclasses that fill _buffer themselves may not have stripped
        # the opening think token that _parse_streaming_increment_impl removes.
        buffer = self._strip_leading_think_start(self._buffer)
        buffer = self._strip_partial_tool_start(buffer, self._streamed_reasoning_tail)
        self._buffer = ""

        if self._force_nonempty_content:
            normal_text = self._accumulated_reasoning + buffer
            self._accumulated_reasoning = ""
            if normal_text:
                return StreamingParseResult(normal_text=normal_text)
            return StreamingParseResult()

        if buffer:
            return StreamingParseResult(reasoning_text=buffer)

        return StreamingParseResult()


class Nemotron3Detector(BaseReasoningFormatDetector):
    """
    Detector for Nemotron3 model.
    Uses the same reasoning format as DeepSeek-R1: (<think>)*(.*)</think>

    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<tool_call>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )


class ReasoningParser:
    """
    Parser that handles both streaming and non-streaming scenarios for extracting
    reasoning content from model outputs.

    Args:
        model_type (str): Type of model to parse reasoning from
        stream_reasoning (bool): If False, accumulates reasoning content until complete.
            If True, streams reasoning content as it arrives.
        tool_call_parser_active (bool): True when this parser's normal text feeds a
            function-call parser rather than going straight to the client. Passed on
            to detectors that accept it (channel-framed formats keep tool framing
            intact for the downstream detector).
    """

    DetectorMap: Dict[str, Type[BaseReasoningFormatDetector]] = {
        "nemotron_3": Nemotron3Detector,
    }

    def __init__(
        self,
        model_type: Optional[str] = None,
        stream_reasoning: bool = True,
        force_reasoning: Optional[bool] = None,
        request=None,
        tokenizer=None,
        tool_call_parser_active: bool = False,
    ):
        if not model_type:
            raise ValueError("Model type must be specified")

        detector_class = self.DetectorMap.get(model_type.lower())
        if not detector_class:
            raise ValueError(f"Unsupported model type: {model_type}")

        chat_template_kwargs = getattr(request, "chat_template_kwargs", None) or {}

        # Only pass force_reasoning if explicitly set, let detectors use their defaults
        kwargs = {"stream_reasoning": stream_reasoning}
        if force_reasoning is not None:
            kwargs["force_reasoning"] = force_reasoning

        if chat_template_kwargs.get("force_nonempty_content") is True:
            kwargs["force_nonempty_content"] = True

        if tokenizer is not None:
            sig = inspect.signature(detector_class)
            if "tokenizer" in sig.parameters:
                kwargs["tokenizer"] = tokenizer

        if tool_call_parser_active:
            sig = inspect.signature(detector_class)
            if "tool_call_parser_active" in sig.parameters:
                kwargs["tool_call_parser_active"] = True

        self.detector = detector_class(**kwargs)

    def parse_non_stream(self, full_text: str) -> Tuple[Optional[str], Optional[str]]:
        """Non-streaming call: one-time parsing"""
        ret = self.detector.detect_and_parse(full_text)
        return ret.reasoning_text, ret.normal_text

    def parse_stream_chunk(self, chunk_text: str) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: incremental parsing"""
        ret = self.detector.parse_streaming_increment(chunk_text)
        return ret.reasoning_text, ret.normal_text

    def parse_stream_end(self) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: flush any detector-specific buffered state once
        the stream ends."""
        ret = self.detector.finish()
        return ret.reasoning_text, ret.normal_text
