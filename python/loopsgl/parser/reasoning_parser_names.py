# Adapted from SGLang main (commit 833eee7): python/sglang/srt/parser/reasoning_parser_names.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the names of reasoning parsers that are not ported.
"""Reasoning parser names, kept in a dependency-free module (see
`function_call/parser_names.py`). A unit test checks that this list matches
`ReasoningParser.DetectorMap`; add a name here when you register a parser.
"""

REASONING_PARSER_NAMES = [
    "inkling",
    "nemotron_3",
]
