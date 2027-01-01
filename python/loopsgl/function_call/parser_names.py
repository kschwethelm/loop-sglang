# Adapted from SGLang main (commit 833eee7): python/sglang/srt/function_call/parser_names.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the names of tool-call parsers that are not ported.
"""Tool-call parser names, kept in a dependency-free module.

`server_args` needs these for the `--tool-call-parser` CLI choices without
importing `function_call_parser` and its dependencies. A unit test checks
this list against `FunctionCallParser.ToolCallParserEnum`; add a name here
when you register a parser.
"""

TOOL_CALL_PARSER_NAMES = [
    "inkling2",
    "qwen3_coder",
]
