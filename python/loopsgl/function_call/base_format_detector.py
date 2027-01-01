# Adapted from SGLang main (commit 833eee7): python/sglang/srt/function_call/base_format_detector.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the JSON-format defaults of detect_and_parse and parse_streaming_increment
# (with parse_base_json), which need partial-JSON parsing, and the structural-tag hooks that
# serve constrained decoding. detect_and_parse and parse_streaming_increment are abstract.

import logging
from abc import ABC, abstractmethod
from typing import Dict, List

from loopsgl.entrypoints.openai.protocol import Tool
from loopsgl.function_call.core_types import StreamingParseResult

logger = logging.getLogger(__name__)

# A call takes a few steps; the bound only stops a detector that never idles.
_MAX_STEPS_PER_CHUNK = 1024


class BaseFormatDetector(ABC):
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(self):
        # Streaming state management
        # Buffer for accumulating incomplete patterns that arrive across multiple streaming chunks
        self._buffer = ""
        # Stores complete tool call info (name and arguments) for each tool being parsed.
        # Used by serving layer for completion handling when streaming ends.
        # Format: [{"name": str, "arguments": dict}, ...]
        self.prev_tool_call_arr: List[Dict] = []
        # Index of currently streaming tool call. Starts at -1 (no active tool),
        # increments as each tool completes. Tracks which tool's arguments are streaming.
        self.current_tool_id: int = -1
        # Flag for whether current tool's name has been sent to client.
        # Tool names sent first with empty parameters, then arguments stream incrementally.
        self.current_tool_name_sent: bool = False
        # Tracks raw JSON string content streamed to client for each tool's arguments.
        # Critical for serving layer to calculate remaining content when streaming ends.
        # Each index corresponds to a tool_id. Example: ['{"location": "San Francisco"', '{"temp": 72']
        self.streamed_args_for_tool: List[str] = []

        # Token configuration (override in subclasses)
        self.bot_token = ""
        self.eot_token = ""
        self.tool_call_separator = ", "

    def _get_tool_indices(self, tools: List[Tool]) -> Dict[str, int]:
        """
        Get a mapping of tool names to their indices in the tools list.

        This utility method creates a dictionary mapping function names to their
        indices in the tools list, which is commonly needed for tool validation
        and ToolCallItem creation.

        Args:
            tools: List of available tools

        Returns:
            Dictionary mapping tool names to their indices
        """
        return {tool.function.name: i for i, tool in enumerate(tools) if tool.function.name}

    @abstractmethod
    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Parses the text in one go. Returns success=True if the format matches, otherwise False.
        Note that leftover_text here represents "content that this parser will not consume further".
        """
        raise NotImplementedError()

    def _ends_with_partial_token(self, buffer: str, bot_token: str) -> int:
        """
        Check if buffer ends with a partial bot_token.
        Return the length of the partial bot_token.

        For some format, the bot_token is not a token in model's vocabulary, such as
        `[TOOL_CALLS] [` in Mistral.
        """
        for i in range(1, min(len(buffer) + 1, len(bot_token))):
            if bot_token.startswith(buffer[-i:]):
                return i
        return 0

    @abstractmethod
    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing with tool validation.
        """
        raise NotImplementedError()

    def parse_streaming_segments(
        self, new_text: str, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        """Parse a streamed chunk, stepping until a step makes no progress.

        A step of parse_streaming_increment can emit as little as one name or
        one argument diff, while a chunk can hold whole calls (batched
        detokenization, stream_interval > 1, speculative decoding).

        A result is sent text first, then calls, so text that follows calls
        opens a new result; the results are in generation order.
        """
        results = [StreamingParseResult()]
        for i in range(_MAX_STEPS_PER_CHUNK):
            text = new_text if i == 0 else ""
            held = self._buffer + text
            step = self.parse_streaming_increment(text, tools)
            if not step.calls and self._buffer == held and not (text and step.normal_text):
                # The step consumed nothing, so the next step would repeat it:
                # send nothing, or resend the buffer as several detectors'
                # error paths do. A detector that keeps its text outside
                # _buffer must send it in one step.
                break
            if step.normal_text and results[-1].calls:
                results.append(StreamingParseResult())
            results[-1].normal_text += step.normal_text
            results[-1].calls.extend(step.calls)
        else:
            logger.error(
                "%s still makes progress after %d steps on one chunk; the rest "
                "of the chunk waits for the next one",
                type(self).__name__,
                _MAX_STEPS_PER_CHUNK,
            )
        return results

    @abstractmethod
    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains function call markers specific to this format.
        """
        raise NotImplementedError()

    def finish_streaming_segments(self, tools: List[Tool]) -> List[StreamingParseResult]:
        """Flush buffered output in generation order."""
        return [self.finish(tools)]

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Called once when the stream ends; flush any buffered state.

        Detectors that hold text back while waiting for a marker that can no
        longer arrive (the stream is over) override this to release it.
        """
        return StreamingParseResult()

    @classmethod
    def parses_without_tools(cls) -> bool:
        """Return True if tool-call markup is parsed even when a request
        declares no tools, so a call to an undeclared tool is not left in content."""
        return False
