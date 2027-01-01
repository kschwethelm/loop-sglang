# Adapted from SGLang main (commit 833eee7): python/sglang/srt/function_call/function_call_parser.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: detectors other than Qwen3CoderDetector and Inkling2Detector, the tool_choice,
# prefix and constrained constructor arguments with the required-tool parser, response-template
# parsing, the tool strict level, and the structural-tag and JSON-schema constraints of
# constrained decoding.

import inspect
import logging
from typing import Dict, List, Optional, Sequence, Tuple, Type

from loopsgl.entrypoints.openai.protocol import Tool
from loopsgl.function_call.base_format_detector import BaseFormatDetector
from loopsgl.function_call.core_types import ToolCallItem
from loopsgl.function_call.inkling2_detector import Inkling2Detector
from loopsgl.function_call.qwen3_coder_detector import Qwen3CoderDetector

logger = logging.getLogger(__name__)


class FunctionCallParser:
    """
    Parser for function/tool calls in model outputs.

    This class handles both streaming and non-streaming parsing of function calls using a detector.
    In streaming scenarios, each time new_text is received, it calls detector.parse_streaming_segments
    and returns the resulting normal_text and calls to the upper layer (or SSE).
    """

    ToolCallParserEnum: Dict[str, Type[BaseFormatDetector]] = {
        "inkling2": Inkling2Detector,
        "qwen3_coder": Qwen3CoderDetector,
    }

    def __init__(
        self,
        tools: List[Tool],
        tool_call_parser: str,
        tokenizer=None,
    ):
        self.tools = tools
        detector_class = self.ToolCallParserEnum.get(tool_call_parser)
        if detector_class:
            kwargs = {}
            if tokenizer is not None:
                sig = inspect.signature(detector_class)
                if "tokenizer" in sig.parameters:
                    kwargs["tokenizer"] = tokenizer
            detector = detector_class(**kwargs)
        else:
            raise ValueError(f"Unsupported tool_call_parser: {tool_call_parser}")

        self.detector = detector

    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains a tool call in the format supported by this parser.
        This delegates to the detector's implementation.

        Args:
            text: The text to check for tool calls

        Returns:
            True if the text contains a tool call, False otherwise
        """
        if not self.tools and not self.detector.parses_without_tools():
            return False
        return self.detector.has_tool_call(text)

    def parse_non_stream(self, full_text: str) -> Tuple[str, list[ToolCallItem]]:
        """
        One-time parsing of the full text to extract tool calls.

        Args:
            full_text: The complete text to parse

        Returns:
            A tuple containing:
            - The remaining text after parsing that was not consumed by the detector (can be treated as normal text)
            - A list of tool calls parsed from the text
        """
        if not self.tools and not self.detector.parses_without_tools():
            return full_text, []
        has_tool_call = self.detector.has_tool_call(full_text)
        parsed_result = self.detector.detect_and_parse(full_text, self.tools)
        tool_call_list = parsed_result.calls
        if tool_call_list or has_tool_call:
            return parsed_result.normal_text, tool_call_list
        else:
            return full_text, []

    def parse_stream_segments(
        self,
        chunk_text: str,
        *,
        finished: bool = False,
        finish_reason: Optional[dict] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
    ) -> list[Tuple[str, list[ToolCallItem]]]:
        """Parse a streamed chunk into (normal_text, calls) segments.

        Each segment is sent text first, then calls; the segments are in
        generation order.
        """
        if not self.tools and not self.detector.parses_without_tools():
            return [(chunk_text, [])]
        results = self.detector.parse_streaming_segments(chunk_text, self.tools)
        if finished:
            results.extend(self.detector.finish_streaming_segments(self.tools))
            if finish_reason is not None:
                self.raise_for_unparsed_call(finish_reason, stop_token_ids=stop_token_ids)
        return [(result.normal_text, result.calls) for result in results]

    def parse_stream_chunk(self, chunk_text: str) -> Tuple[str, list[ToolCallItem]]:
        """
        Streaming incremental parsing of chunks of text as they arrive.

        parse_stream_segments merged into one pair, for callers that do not
        depend on the order of text and calls.

        Args:
            chunk_text: The new chunk of text to parse

        Returns:
            A tuple containing:
            - The normal text that should be displayed to the user
            - A list of tool calls parsed from the chunk
        """
        normal_text, calls = "", []
        for text, segment_calls in self.parse_stream_segments(chunk_text):
            normal_text += text
            calls.extend(segment_calls)
        return normal_text, calls

    def parse_stream_end(self) -> Tuple[str, list[ToolCallItem]]:
        """Flush detector state once the stream ends.

        Text a detector held back waiting for a marker (which can no longer
        arrive) is released as normal text; see BaseFormatDetector.finish().
        """
        if not self.tools and not self.detector.parses_without_tools():
            return "", []
        sp_result = self.detector.finish(self.tools)
        return sp_result.normal_text, sp_result.calls

    def raise_for_unparsed_call(
        self,
        finish_reason: Optional[dict],
        stop_token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Raise the ToolCallParseError the detector recorded for a call it
        dropped, when the model ended the turn itself.

        A response cut by the token limit, an abort, a stop string, or a
        caller stop token id may end inside a call; its finish reason already
        says so.
        """
        error = getattr(self.detector, "parse_error", None)
        if (
            error is None
            or not isinstance(finish_reason, dict)
            or finish_reason.get("type") != "stop"
        ):
            return
        matched = finish_reason.get("matched")
        if isinstance(matched, str):
            return
        if stop_token_ids and isinstance(matched, int) and matched in stop_token_ids:
            return
        raise error
