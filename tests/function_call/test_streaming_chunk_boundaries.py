# Adapted from SGLang main (commit 833eee7):
# test/registered/unit/function_call/test_streaming_chunk_boundaries.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: samples and known failures of tool-call parsers that are not ported.
# Global context: tests use unittest.TestCase for CustomTestCase.
"""Streamed tool calls must not depend on how the output is chunked.

Every registered tool-call parser receives the same two-call model output,
streamed three ways: one call per chunk, both calls in one chunk, and one token
per chunk. The client must receive both calls, each name once and the full
arguments, with no tool-call markup in the content.
"""

import json
import re
import unittest
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple

from loopsgl.entrypoints.openai.protocol import ChatCompletionRequest, Function, Tool
from loopsgl.entrypoints.openai.serving_chat import OpenAIServingChat
from loopsgl.function_call.function_call_parser import FunctionCallParser

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="get_weather",
            description="Get the current weather in a city",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        ),
    ),
    Tool(
        type="function",
        function=Function(
            name="get_time",
            description="Get the current time in a timezone",
            parameters={
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"],
            },
        ),
    ),
]

EXPECTED_CALLS = [
    ("get_weather", {"city": "Paris", "unit": "celsius"}),
    ("get_time", {"timezone": "UTC"}),
]

MODES = ("one_call_per_chunk", "both_calls_in_one_chunk", "one_token_per_chunk")


@dataclass(frozen=True)
class Sample:
    """The model output for EXPECTED_CALLS, in one parser's format."""

    calls: Tuple[str, str]
    prefix: str = ""
    separator: str = ""
    suffix: str = ""
    # Markers that are a single token in the model's vocabulary.
    special_tokens: Tuple[str, ...] = ()

    def text(self) -> str:
        return self.prefix + self.separator.join(self.calls) + self.suffix

    def one_call_per_chunk(self) -> List[str]:
        first, second = self.calls
        return [self.prefix + first, self.separator + second + self.suffix]

    def both_calls_in_one_chunk(self) -> List[str]:
        return [self.text()]

    def one_token_per_chunk(self) -> List[str]:
        # Text between special tokens is split per character, which covers
        # every way a tokenizer can split it.
        if not self.special_tokens:
            return list(self.text())
        tokens = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "(" + "|".join(map(re.escape, tokens)) + ")"
        chunks = []
        for part in re.split(pattern, self.text()):
            chunks.extend([part] if part in self.special_tokens else list(part))
        return chunks


def _calls(call: str, arg: str = "", arg_sep: str = "") -> Tuple[str, str]:
    """EXPECTED_CALLS rendered with the `call` template.

    `call` can use {i}, {name}, {args_json}, and {args}: each argument rendered
    with the `arg` template ({k}, {v}), joined by `arg_sep`.
    """
    return tuple(
        call.format(
            i=i,
            name=name,
            args_json=json.dumps(args),
            args=arg_sep.join(arg.format(k=k, v=v) for k, v in args.items()),
        )
        for i, (name, args) in enumerate(EXPECTED_CALLS)
    )


# Each sample follows the model's chat template for assistant tool calls, or
# the detector's documented format where the template is not public.

_QWEN3_CODER = Sample(
    calls=_calls(
        "<tool_call>\n<function={name}>\n{args}</function>\n</tool_call>",
        "<parameter={k}>\n{v}\n</parameter>\n",
    ),
    separator="\n",
    special_tokens=("<tool_call>", "</tool_call>"),
)

# thinkingmachines/Inkling-2-Mini.
_INKLING = Sample(
    calls=tuple(
        f"<|message_model|>{name}<|content_invoke_tool_json|>"
        + json.dumps({"name": name, "args": args}, separators=(",", ":"))
        + "<|end_message|>"
        for name, args in EXPECTED_CALLS
    ),
    special_tokens=(
        "<|message_model|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
    ),
)

SAMPLES = {
    "inkling2": _INKLING,
    "qwen3_coder": _QWEN3_CODER,
}

# Parsers that cannot be driven from a fixed sample, with the reason.
NOT_COVERED: dict[str, str] = {}

# (parser, mode) pairs that fail on main. Remove an entry when its fix lands.
KNOWN_FAILURES: dict[tuple[str, str], str] = {}

_REQUEST = ChatCompletionRequest(
    model="test",
    messages=[{"role": "user", "content": "Weather in Paris and the time in UTC?"}],
    tools=TOOLS,
)


def _stream(parser_name: str, chunks: List[str]):
    """Feed chunks through the parser as the chat server does for a stream.

    Returns the streamed content and, per tool index, the names sent and the
    concatenated arguments.
    """
    parser = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name)
    results = [parser.parse_stream_chunk(chunk) for chunk in chunks]
    results.append(parser.parse_stream_end())

    content = "".join(text for text, _ in results)
    names, arguments = defaultdict(list), defaultdict(str)
    for _, calls in results:
        for call in calls:
            if call.name:
                names[call.tool_index].append(call.name)
            arguments[call.tool_index] += call.parameters

    # The server sends the arguments of the last call that were not streamed.
    flush = OpenAIServingChat._check_for_unstreamed_tool_args(
        None,
        parser,
        content={"meta_info": {"id": "chatcmpl-test"}},
        request=_REQUEST,
        index=0,
        created=0,
    )
    if flush:
        delta = json.loads(flush[len("data: ") :])["choices"][0]["delta"]
        for call in delta["tool_calls"]:
            arguments[call["index"]] += call["function"]["arguments"]
    return content, names, arguments


class TestStreamingChunkBoundaries(unittest.TestCase):
    def test_every_registered_parser_is_covered(self):
        self.assertEqual(
            set(SAMPLES) | set(NOT_COVERED), set(FunctionCallParser.ToolCallParserEnum)
        )

    def test_samples_parse_without_streaming(self):
        for name, sample in SAMPLES.items():
            with self.subTest(parser=name):
                parser = FunctionCallParser(tools=TOOLS, tool_call_parser=name)
                content, calls = parser.parse_non_stream(sample.text())
                self.assertEqual(content.strip(), "")
                self.assertEqual(
                    [(c.name, json.loads(c.parameters)) for c in calls],
                    EXPECTED_CALLS,
                )

    def _check_stream(self, parser_name: str, chunks: List[str]):
        content, names, arguments = _stream(parser_name, chunks)
        self.assertEqual(content.strip(), "", "tool-call text leaked into content")
        self.assertEqual(sorted(arguments), list(range(len(EXPECTED_CALLS))))
        received = [(names.get(i), json.loads(arguments[i] or "{}")) for i in sorted(arguments)]
        self.assertEqual(received, [([name], args) for name, args in EXPECTED_CALLS])


def _make_test(parser_name: str, mode: str):
    def test(self):
        self._check_stream(parser_name, getattr(SAMPLES[parser_name], mode)())

    if (parser_name, mode) in KNOWN_FAILURES:
        test = unittest.expectedFailure(test)
    return test


for _name in SAMPLES:
    for _mode in MODES:
        _test_name = "test_{}_{}".format(re.sub(r"\W", "_", _name), _mode)
        setattr(TestStreamingChunkBoundaries, _test_name, _make_test(_name, _mode))


if __name__ == "__main__":
    unittest.main()
