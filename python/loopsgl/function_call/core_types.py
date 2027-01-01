# Adapted from SGLang main (commit 833eee7): python/sglang/srt/function_call/core_types.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: StructureInfo and _GetInfoFunc, which serve structural-tag constraints.

from typing import List, Optional

from pydantic import BaseModel, Field


class ToolCallParseError(ValueError):
    """Model output that opens a tool call and cannot be parsed into one.

    ``error_type`` is the error type the client receives: ``incomplete_tool_call``
    for a call the output ends inside, ``malformed_tool_call`` for a closed call
    whose body is not valid.
    """

    def __init__(self, message: str, *, error_type: str):
        super().__init__(message)
        self.error_type = error_type


class ToolCallItem(BaseModel):
    """Simple encapsulation of the parsed ToolCall result for easier usage in streaming contexts."""

    tool_index: int
    name: Optional[str] = None
    parameters: str  # JSON string
    source_text: Optional[str] = Field(default=None, exclude=True)


class StreamingParseResult(BaseModel):
    """Result of streaming incremental parsing."""

    normal_text: str = ""
    calls: List[ToolCallItem] = []
