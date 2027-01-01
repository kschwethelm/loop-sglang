# Adapted from SGLang main (commit 833eee7): test/registered/unit/function_call/test_function_call_parser.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: tests of detectors that are not ported, the BaseFormatDetector JSON streaming
# tests, the structural-tag and constraint tests, the removed-parser test, and TestStreamChunkOrder,
# which covers glm47's per-call segments (qwen3_coder returns one segment per chunk).
import json
import unittest
from unittest.mock import patch

from loopsgl.entrypoints.openai.protocol import Function, Tool
from loopsgl.function_call.core_types import StreamingParseResult
from loopsgl.function_call.function_call_parser import FunctionCallParser
from loopsgl.function_call.parser_names import TOOL_CALL_PARSER_NAMES
from loopsgl.function_call.qwen3_coder_detector import Qwen3CoderDetector
from loopsgl.function_call.utils import get_schema_properties


class TestQwen3CoderDetector(unittest.TestCase):
    """Test suite for Qwen3CoderDetector."""

    def setUp(self):
        """Initialize test fixtures before each test method."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_current_weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                            "days": {"type": "integer"},
                        },
                        "required": ["location"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="sql_interpreter",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "dry_run": {"type": "boolean"},
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="TodoWrite",
                    parameters={
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "content": {"type": "string"},
                                        "status": {"type": "string"},
                                    },
                                    "required": ["content", "status"],
                                },
                            },
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_current_time",
                    parameters={
                        "type": "object",
                        "properties": {
                            "cities": {
                                "anyOf": [
                                    {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    {"type": "null"},
                                ],
                                "default": None,
                            }
                        },
                    },
                ),
            ),
        ]
        self.detector = Qwen3CoderDetector()

    # ==================== Basic Functionality Tests ====================

    def test_plain_text_only(self):
        """
        Test parsing of plain text without any tool calls.

        Scenario: Input contains only plain text, no tool call markers.
        Purpose: Verify that plain text is correctly identified and no false tool calls are detected.
        """
        text = "This is plain text without any tool calls."
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, text)
        self.assertEqual(len(result.calls), 0)

    def test_single_tool_call_with_text_prefix(self):
        """
        Test parsing of tool call with preceding text.

        Scenario: Input has plain text followed by a tool call.
        Purpose: Verify correct separation of text and tool call.
        """
        text = """Let me check the weather for you.

<tool_call>
<function=get_current_weather>
<parameter=location>New York</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertTrue(result.normal_text.startswith("Let me check"))
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_current_weather")

    def test_multiple_tool_calls(self):
        """
        Test parsing of multiple consecutive tool calls.

        Scenario: Input contains two tool calls one after another.
        Purpose: Verify that multiple tool calls are correctly identified and parsed.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>New York</parameter>
</function>
</tool_call>
<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT * FROM users</parameter>
<parameter=dry_run>True</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_current_weather")
        self.assertEqual(result.calls[1].name, "sql_interpreter")

        params1 = json.loads(result.calls[0].parameters)
        self.assertEqual(params1["location"], "New York")

        params2 = json.loads(result.calls[1].parameters)
        self.assertEqual(params2["query"], "SELECT * FROM users")
        self.assertEqual(params2["dry_run"], True)

    # ==================== Streaming Tests ====================

    def test_streaming_single_tool_call(self):
        """
        Test streaming parsing of a single tool call.

        Scenario: Tool call is fed incrementally in chunks.
        Purpose: Verify streaming parser correctly assembles tool call from chunks.
        """
        chunks = [
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>",
            "Boston",
            "</parameter>",
            "<parameter=unit>celsius</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        all_calls = []
        collected_params = ""

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)
            for call in result.calls:
                if call.parameters:
                    collected_params += call.parameters

        # Verify we got the tool call
        self.assertGreater(len(all_calls), 0)

        # Verify parameters were collected
        if collected_params:
            params = json.loads(collected_params)
            self.assertEqual(params["location"], "Boston")
            self.assertEqual(params["unit"], "celsius")

    def test_streaming_with_text_and_tool(self):
        """
        Test streaming parsing with mixed text and tool call.

        Scenario: Stream contains plain text followed by a tool call.
        Purpose: Verify correct separation in streaming mode.
        """
        chunks = [
            "Let me ",
            "help you.\n\n",
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>Paris</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        full_text = ""
        all_calls = []

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            if result.normal_text:
                full_text += result.normal_text
            all_calls.extend(result.calls)

        self.assertTrue(full_text.startswith("Let me"))
        self.assertGreater(len(all_calls), 0)

    # ==================== Parameter Type Tests ====================

    def _check_structured_union_value(self, schema, raw_value, expected, definitions=None):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="record",
                    parameters={
                        "type": "object",
                        "properties": {"value": schema},
                        "$defs": definitions or {},
                    },
                ),
            )
        ]
        text = (
            "<tool_call><function=record><parameter=value>"
            f"{raw_value}</parameter></function></tool_call>"
        )
        for chunk_size in (0, 1, 7):
            with self.subTest(schema=schema, raw_value=raw_value, chunk_size=chunk_size):
                detector = Qwen3CoderDetector()
                if chunk_size == 0:
                    calls = detector.detect_and_parse(text, tools).calls
                else:
                    calls = []
                    for offset in range(0, len(text), chunk_size):
                        calls.extend(
                            detector.parse_streaming_increment(
                                text[offset : offset + chunk_size], tools
                            ).calls
                        )
                arguments = json.loads("".join(call.parameters for call in calls))
                self.assertEqual(arguments, {"value": expected})

    def test_structured_string_unions_preserve_objects_and_arrays(self):
        """Object/array alternatives must survive one arguments decode in either mode."""
        for value in ({"city": "Paris"}, [{"city": "Paris"}]):
            object_schema = {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
            structured = (
                object_schema
                if isinstance(value, dict)
                else {"type": "array", "items": object_schema}
            )
            for keyword in ("anyOf", "oneOf"):
                for branches in (
                    [{"type": "string"}, structured],
                    [structured, {"type": "string"}],
                ):
                    self._check_structured_union_value(
                        {keyword: branches}, json.dumps(value), value
                    )

    def test_union_plain_text_skips_json_decoding(self):
        """Plain union strings must not pay for a failed JSON decode."""
        detector = Qwen3CoderDetector()
        for alternative in ("object", "null"):
            schema = {"anyOf": [{"type": "string"}, {"type": alternative}]}
            with patch("loopsgl.function_call.qwen3_coder_detector.json.loads") as loads:
                raw = "  Paris, France  "
                self.assertEqual(
                    detector._convert_param_value(raw, "value", {"value": schema}, "record"),
                    raw,
                )
                loads.assert_not_called()
        for raw, expected in (("  {}", {}), ("  []", [])):
            self._check_structured_union_value(
                {"anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}]},
                raw,
                expected,
            )

    def test_structured_union_conversion_preserves_string_values(self):
        """Structured decoding must not reinterpret plain strings or scalar unions."""
        union = {"anyOf": [{"type": "string"}, {"type": "object"}]}
        for schema, raw in (
            ({"type": "string"}, '{"city":"Paris"}'),
            (union, "Paris, France"),
            (union, '{"city":'),
            (union, '"Paris"'),
            ({"anyOf": [{"type": "number"}, {"type": "string"}]}, "250"),
            ({"anyOf": [{"type": "boolean"}, {"type": "string"}]}, "true"),
        ):
            self._check_structured_union_value(schema, raw, raw)

    def test_union_nonfinite_numbers_remain_strings(self):
        """Nested non-finite numbers must not produce invalid argument JSON."""
        schema = {"anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}]}
        for number in ("NaN", "Infinity", "-Infinity", "1e309", "-1e309"):
            for raw in (f'{{"number":{number}}}', f"[{number}]"):
                self._check_structured_union_value(schema, raw, raw)
        self._check_structured_union_value(
            schema, '[1.5,1e3,"NaN","Infinity"]', [1.5, 1000.0, "NaN", "Infinity"]
        )

    def test_union_validation_errors_preserve_tool_calls(self):
        """Invalid or recursive schemas must preserve strings in both parse modes."""
        for branch in (
            {"$id": "urn:recursive", "$ref": "urn:recursive"},
            {"type": "map"},
            {"type": "array", "items": [{"type": "string"}]},
        ):
            schema = {"anyOf": [{"type": "string"}, branch]}
            raw = '["Paris"]' if branch.get("type") == "array" else "{}"
            self._check_structured_union_value(schema, raw, raw)

    def test_structured_union_conversion_requires_schema_match(self):
        """A decoded structure must satisfy constraints, including oneOf exclusivity."""
        object_schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        for schema, raw in (
            ({"anyOf": [{"type": "string"}, object_schema]}, '{"country":"France"}'),
            ({"anyOf": [{"type": "string"}, object_schema]}, '{"city":123}'),
            (
                {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "[123]",
            ),
            (
                {"oneOf": [{"type": "string"}, object_schema, {"type": "object"}]},
                '{"city":"Paris"}',
            ),
            ({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/missing"}]}, "{}"),
        ):
            self._check_structured_union_value(schema, raw, raw)

    def test_union_references_use_enclosing_schema(self):
        """Root definitions must resolve without losing their validation constraints."""
        definitions = {
            "City": {"type": "string"},
            "Location": {
                "type": "object",
                "properties": {"city": {"$ref": "#/$defs/City"}},
                "required": ["city"],
            },
        }
        for keyword in ("anyOf", "oneOf"):
            schema = {keyword: [{"type": "string"}, {"$ref": "#/$defs/Location"}]}
            for raw, expected in (
                ('{"city":"Paris"}', {"city": "Paris"}),
                ('{"city":123}', '{"city":123}'),
                ('{"country":"France"}', '{"country":"France"}'),
            ):
                self._check_structured_union_value(schema, raw, expected, definitions)

    def test_union_schema_references_never_fetch(self):
        """Unresolved external references must not trigger network access."""
        with patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Unexpected schema fetch"),
        ):
            self._check_structured_union_value(
                {
                    "anyOf": [
                        {"type": "string"},
                        {"$ref": "https://example.invalid/schema"},
                    ]
                },
                "{}",
                "{}",
            )

    def test_integer_parameter_conversion(self):
        """
        Test correct type conversion for integer parameters.

        Scenario: Tool call with integer parameter.
        Purpose: Verify integer values are correctly parsed and typed.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>Tokyo</parameter>
<parameter=days>5</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["days"], int)
        self.assertEqual(params["days"], 5)

    def test_boolean_parameter_conversion(self):
        """
        Test correct type conversion for boolean parameters.

        Scenario: Tool call with boolean parameter.
        Purpose: Verify boolean values are correctly parsed.
        """
        text = """<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT 1</parameter>
<parameter=dry_run>True</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["dry_run"], bool)
        self.assertEqual(params["dry_run"], True)

    def test_complex_array_parameter(self):
        """
        Test parsing of complex array parameters.

        Scenario: Tool call with array of objects as parameter.
        Purpose: Verify complex nested structures are correctly parsed.
        """
        text = """<tool_call>
<function=TodoWrite>
<parameter=todos>
[
  {"content": "Buy groceries", "status": "pending"},
  {"content": "Finish report", "status": "completed"}
]
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["todos"], list)
        self.assertEqual(len(params["todos"]), 2)
        self.assertEqual(params["todos"][0]["content"], "Buy groceries")
        self.assertEqual(params["todos"][1]["status"], "completed")

    def test_anyof_array_parameter_conversion(self):
        """
        Test array parameter conversion for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is represented by anyOf.
        Purpose: Verify array values are parsed as arrays, not JSON-looking strings.
        """
        text = """<tool_call>
<function=get_current_time>
<parameter=cities>
["NYC"]
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["cities"], list)
        self.assertEqual(params["cities"], ["NYC"])

    def test_anyof_array_parameter_conversion_null(self):
        """
        Test 'null' is converted correctly for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is represented by anyOf.
        Purpose: Verify null values are parsed as 'None', not as strings.
        """
        text = """<tool_call>
<function=get_current_time>
<parameter=cities>
null
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["cities"], None)

    def test_streaming_anyof_array_parameter_conversion(self):
        """
        Test streaming array parameter conversion for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is streamed in Qwen3 Coder format.
        Purpose: Verify the streamed JSON fragments encode an array value, not a string value.
        """
        chunks = [
            "<tool_call>",
            "<function=get_current_time>",
            "<parameter=cities>",
            '["NYC"]',
            "</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        collected_params = ""

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                if call.parameters:
                    collected_params += call.parameters

        params = json.loads(collected_params)
        self.assertIsInstance(params["cities"], list)
        self.assertEqual(params["cities"], ["NYC"])

    # ==================== Edge Cases ====================

    def test_empty_parameter_value(self):
        """
        Test handling of empty parameter values.

        Scenario: Tool call with empty parameter value.
        Purpose: Verify empty values are handled gracefully.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location></parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "")

    def test_parameter_with_special_characters(self):
        """
        Test handling of parameters with special characters.

        Scenario: Parameter value contains special characters like quotes, newlines.
        Purpose: Verify special characters are correctly preserved.
        """
        text = """<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT * FROM users WHERE name = 'John "Doe"'</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIn("John", params["query"])
        self.assertIn("Doe", params["query"])

    def test_incomplete_tool_call(self):
        """
        Test handling of incomplete tool call at end of stream.

        Scenario: Stream ends with an incomplete tool call (missing closing tag).
        Purpose: Verify detector handles incomplete input gracefully without crashing.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>London"""

        # Should not crash
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertIsInstance(result, StreamingParseResult)

    def test_nested_anyof_array_with_multiple_types_parameter_conversion(self):
        """
        Test several edge cases of parameter conversion for nullable anyOf schemas.
        1) Test nested anyOf 'T | None' extracts 'T' correctly.
        2) Test that order of null and non-null type doesn't affect schema parsing.
        3) Test that list of multiple types (including dict) is parsed correctly.
        """

        tool = Tool(
            type="function",
            function=Function(
                name="process_optional_list",
                parameters={
                    "type": "object",
                    "properties": {
                        "optional_items_to_process": {
                            "anyOf": [
                                {
                                    "anyOf": [
                                        # Note: here "null" is listed before the non-null type.
                                        {"type": "null"},
                                        {
                                            "anyOf": [
                                                {
                                                    "type": "array",
                                                    "items": {},
                                                },
                                                {"type": "null"},
                                            ],
                                        },
                                    ],
                                },
                                {"type": "null"},
                            ],
                            "default": None,
                        }
                    },
                },
            ),
        )

        text = """<tool_call>
<function=process_optional_list>
<parameter=optional_items_to_process>
[true, null, {"enabled": false}]
</parameter>
</function>
</tool_call>"""

        result = self.detector.detect_and_parse(text, [tool])

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["optional_items_to_process"], list)
        self.assertEqual(params["optional_items_to_process"], [True, None, {"enabled": False}])


class TestGetSchemaProperties(unittest.TestCase):
    def test_flat_properties(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        self.assertEqual(get_schema_properties(schema), {"a": {"type": "string"}})

    def test_top_level_combinators(self):
        schema = {
            "type": "object",
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "acme"},
                        "payload": {"type": "object"},
                    },
                },
                {"type": "object", "properties": {"kind": {"const": "other"}}},
            ],
        }
        # duplicate keys resolve to the first branch that declares them
        self.assertEqual(
            get_schema_properties(schema),
            {"kind": {"const": "acme"}, "payload": {"type": "object"}},
        )

    def test_anyof_allof_and_nesting(self):
        anyof = {"anyOf": [{"properties": {"x": {"type": "integer"}}}, {"type": "null"}]}
        self.assertEqual(get_schema_properties(anyof), {"x": {"type": "integer"}})
        allof = {
            "allOf": [
                {"oneOf": [{"properties": {"y": {"type": "boolean"}}}]},
                {"properties": {"z": {"type": "string"}}},
            ]
        }
        self.assertEqual(
            get_schema_properties(allof),
            {"y": {"type": "boolean"}, "z": {"type": "string"}},
        )

    def test_non_dict_and_missing(self):
        self.assertEqual(get_schema_properties(None), {})
        self.assertEqual(
            get_schema_properties(
                {"type": "object"},
            ),
            {},
        )
        self.assertEqual(get_schema_properties({"oneOf": "not-a-list"}), {})


class TestTopLevelCompositeToolSchema(unittest.TestCase):
    """Parsers must resolve argument types when tool ``parameters`` declares
    its properties under a top-level anyOf/oneOf/allOf instead of directly."""

    def setUp(self):
        self.oneof_tools = [
            Tool(
                type="function",
                function=Function(
                    name="acme",
                    description="Send a value to Acme.",
                    parameters={
                        "type": "object",
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "kind": {"const": "acme"},
                                    "payload": {
                                        "type": "object",
                                        "properties": {
                                            "value": {"type": "string"},
                                        },
                                        "required": ["value"],
                                    },
                                },
                                "required": ["kind", "payload"],
                            },
                            {
                                "type": "object",
                                "properties": {"kind": {"const": "other"}},
                                "required": ["kind"],
                            },
                        ],
                    },
                ),
            ),
        ]
        self.flat_tools = [
            Tool(
                type="function",
                function=Function(
                    name="acme",
                    description="Send a value to Acme.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string"},
                            "payload": {
                                "type": "object",
                                "properties": {"value": {"type": "string"}},
                                "required": ["value"],
                            },
                        },
                        "required": ["kind", "payload"],
                    },
                ),
            ),
        ]
        self.qwen_text = (
            "<tool_call><function=acme>"
            "<parameter=kind>acme</parameter>"
            '<parameter=payload>{"value": "hello"}</parameter>'
            "</function></tool_call>"
        )
        self.expected = {"kind": "acme", "payload": {"value": "hello"}}

    def _stream_arguments(self, detector, text, tools, chunk_size=8):
        name = None
        arguments = ""
        for i in range(0, len(text), chunk_size):
            result = detector.parse_streaming_increment(text[i : i + chunk_size], tools)
            for call in result.calls:
                if call.name:
                    name = call.name
                arguments += call.parameters
        return name, arguments

    def test_qwen3_coder_detect_and_parse(self):
        detector = Qwen3CoderDetector()
        result = detector.detect_and_parse(self.qwen_text, self.oneof_tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(json.loads(result.calls[0].parameters), self.expected)

    def test_qwen3_coder_streaming(self):
        detector = Qwen3CoderDetector()
        name, arguments = self._stream_arguments(detector, self.qwen_text, self.oneof_tools)
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)


class TestToolCallParserNames(unittest.TestCase):
    def test_matches_registry(self):
        # `server_args` builds the --tool-call-parser choices from this list to
        # keep the registry, and its dependencies, out of argument parsing.
        self.assertEqual(
            sorted(TOOL_CALL_PARSER_NAMES),
            sorted(FunctionCallParser.ToolCallParserEnum),
        )


if __name__ == "__main__":
    unittest.main()
