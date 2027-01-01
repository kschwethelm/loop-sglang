# Adapted from SGLang main (commit 833eee7): test/registered/unit/server_args/test_server_args.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every test class except TestParserChoices.
# Global context: tests use unittest.TestCase for CustomTestCase.
import argparse
import unittest
from unittest.mock import patch

import loopsgl.server_args as server_args_module
from loopsgl.server_args import ServerArgs


class TestParserChoices(unittest.TestCase):
    """The choices come from dependency-free name lists, but a plugin that
    registers a parser before argument parsing must still be accepted."""

    def test_a_plugin_registered_parser_is_accepted(self):
        from loopsgl.function_call.function_call_parser import FunctionCallParser
        from loopsgl.parser.reasoning_parser import ReasoningParser

        ReasoningParser.DetectorMap["plugin-reasoning"] = object
        FunctionCallParser.ToolCallParserEnum["plugin-toolcall"] = object
        try:
            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            args = parser.parse_args(
                [
                    "--model-path",
                    "dummy-model",
                    "--reasoning-parser",
                    "plugin-reasoning",
                    "--tool-call-parser",
                    "plugin-toolcall",
                ]
            )
        finally:
            del ReasoningParser.DetectorMap["plugin-reasoning"]
            del FunctionCallParser.ToolCallParserEnum["plugin-toolcall"]
        self.assertEqual(args.reasoning_parser, "plugin-reasoning")
        self.assertEqual(args.tool_call_parser, "plugin-toolcall")

    def test_name_lists_are_used_when_the_registries_are_not_imported(self):
        from loopsgl.function_call.parser_names import TOOL_CALL_PARSER_NAMES
        from loopsgl.parser.reasoning_parser_names import REASONING_PARSER_NAMES

        with patch.dict(server_args_module.sys.modules):
            server_args_module.sys.modules.pop("loopsgl.parser.reasoning_parser", None)
            server_args_module.sys.modules.pop("loopsgl.function_call.function_call_parser", None)
            self.assertEqual(
                server_args_module._reasoning_parser_choices(),
                list(REASONING_PARSER_NAMES),
            )
            self.assertEqual(
                server_args_module._tool_call_parser_choices(),
                list(TOOL_CALL_PARSER_NAMES),
            )


if __name__ == "__main__":
    unittest.main()
