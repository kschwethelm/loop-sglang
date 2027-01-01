# Adapted from SGLang main (commit 833eee7): test/registered/unit/parser/test_reasoning_parser.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: tests of detectors that are not ported, the Kimi-K2 tool interruption test,
# the Kimi streaming scenario, and the continue_final_message request test.
# Global context: cases written for the qwen3 and glm45 parsers run on nemotron_3, which uses the
# same <think> and <tool_call> tokens; DeepSeekR1Detector cases run on Nemotron3Detector with
# forced reasoning (DeepSeek-R1's default); tests use unittest.TestCase for CustomTestCase.
"""Unit tests for loopsgl/parser/reasoning_parser.py"""

import functools
import unittest

from loopsgl.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    Nemotron3Detector,
    ReasoningParser,
)

ForcedReasoningNemotron3Detector = functools.partial(Nemotron3Detector, force_reasoning=True)


class TestBaseReasoningFormatDetector(unittest.TestCase):
    def setUp(self):
        self.detector = BaseReasoningFormatDetector(
            think_start_token="<think>",
            think_end_token="</think>",
            force_reasoning=False,
            stream_reasoning=True,
        )

    def test_detect_and_parse_normal_text(self):
        """Test parsing normal text without reasoning."""
        text = "This is normal text"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_detect_and_parse_with_start_token(self):
        """Test parsing text starting with think token."""
        text = "<think>This is reasoning"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "")

    def test_detect_and_parse_complete_reasoning(self):
        """Test parsing complete reasoning block."""
        text = "<think>This is reasoning</think>This is normal"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "This is normal")

    def test_detect_and_parse_force_reasoning(self):
        """Test forced reasoning mode."""
        detector = BaseReasoningFormatDetector("<think>", "</think>", force_reasoning=True)
        text = "This should be reasoning"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This should be reasoning")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_normal(self):
        """Test streaming parse of normal text."""
        result = self.detector.parse_streaming_increment("Hello world")
        self.assertEqual(result.normal_text, "Hello world")
        self.assertEqual(result.reasoning_text, "")

    def test_parse_streaming_increment_partial_token(self):
        """Test streaming parse with partial token."""
        # Test partial start token
        result = self.detector.parse_streaming_increment("<thi")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")

        # Reset detector and test partial end token when in reasoning mode
        detector = BaseReasoningFormatDetector("<think>", "</think>")
        detector._in_reasoning = True
        result = detector.parse_streaming_increment("</thi")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")

    def test_parse_streaming_increment_complete_start(self):
        """Test streaming parse with complete start token."""
        result = self.detector.parse_streaming_increment("<think>")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")
        self.assertTrue(self.detector._in_reasoning)
        self.assertTrue(self.detector.stripped_think_start)

    def test_parse_streaming_increment_reasoning_content(self):
        """Test streaming parse of reasoning content."""
        # First add start token
        self.detector.parse_streaming_increment("<think>")

        # Then add reasoning content
        result = self.detector.parse_streaming_increment("reasoning content")
        self.assertEqual(result.reasoning_text, "reasoning content")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_end_token(self):
        """Test streaming parse with end token."""
        # Start reasoning mode
        self.detector.parse_streaming_increment("<think>")
        self.detector.parse_streaming_increment("reasoning")

        # End reasoning: the reasoning content accumulated in previous calls is cleared when end token is found
        result = self.detector.parse_streaming_increment("</think>normal text")
        self.assertEqual(result.reasoning_text, "")  # Buffer cleared, returns empty
        self.assertEqual(result.normal_text, "normal text")
        self.assertFalse(self.detector._in_reasoning)

    def test_parse_streaming_increment_no_stream_reasoning(self):
        """Test streaming parse without streaming reasoning."""
        detector = BaseReasoningFormatDetector("<think>", "</think>", stream_reasoning=False)

        # Start reasoning mode
        detector.parse_streaming_increment("<think>")

        # Add reasoning content; it should not return content
        result = detector.parse_streaming_increment("reasoning content")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_mixed_content(self):
        """Test streaming parse with mixed content in one chunk."""
        result = self.detector.parse_streaming_increment("<think>reasoning</think>normal")
        self.assertEqual(result.reasoning_text, "reasoning")
        self.assertEqual(result.normal_text, "normal")

    def test_finish_flushes_truncated_reasoning_no_stream_reasoning(self):
        """Bug regression: with stream_reasoning=False the base detector buffers
        the whole thinking block and only emits it on </think>. A stream cut
        short (e.g. max_tokens) before </think> left the trace stuck in _buffer,
        and finish() dropped it. finish() must now emit it as reasoning, with the
        opening think token stripped, matching the non-streaming path."""
        detector = BaseReasoningFormatDetector("<think>", "</think>", stream_reasoning=False)
        detector.parse_streaming_increment("<think>")
        self.assertEqual(detector.parse_streaming_increment("half a thought").reasoning_text, "")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "half a thought")
        self.assertEqual(end.normal_text, "")
        # State is cleared, so a second finish() is a no-op (no duplicate flush).
        self.assertEqual(detector._buffer, "")
        self.assertEqual(detector.finish().reasoning_text, "")

    def test_finish_flushes_partial_end_tag_when_streaming_reasoning(self):
        """With stream_reasoning=True everything in _buffer at the end of the
        stream is a trailing slice that was held back precisely because it could
        still have grown into `</think>`, so it was never emitted. Since the
        stream ended it never became a token, and dropping it would lose content
        whose only crime is looking like the start of one -- reasoning ending in
        a literal `<` is the common case. Flushing matches stream_reasoning=False
        and the non-streaming path, which both keep it."""
        detector = BaseReasoningFormatDetector("<think>", "</think>", stream_reasoning=True)
        self.assertEqual(
            detector.parse_streaming_increment("<think>thought").reasoning_text,
            "thought",
        )
        self.assertEqual(detector.parse_streaming_increment("</thi").reasoning_text, "")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "</thi")
        self.assertEqual(end.normal_text, "")
        # State is cleared, so a second finish() is a no-op.
        self.assertEqual(detector._buffer, "")
        self.assertEqual(detector.finish().reasoning_text, "")


class TestNemotron3Detector(unittest.TestCase):
    def setUp(self):
        self.detector = Nemotron3Detector()

    def test_detect_and_parse_no_thinking(self):
        """Test parsing without thinking tokens."""
        text = "Direct answer without thinking."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_detect_and_parse_reasoning_only(self):
        """Test parsing when output is all reasoning (no content after </think>)."""
        text = "<think>All reasoning, no answer</think>"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "All reasoning, no answer")
        self.assertEqual(result.normal_text, "")

    def test_force_nonempty_content_swaps_when_no_normal_text(self):
        """Test force_nonempty_content swaps reasoning to content when content is empty."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        text = "<think>All reasoning, no answer</think>"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, "All reasoning, no answer")
        self.assertEqual(result.reasoning_text, "")

    def test_force_nonempty_content_no_swap_when_normal_text_exists(self):
        """Test force_nonempty_content does not swap when content already exists."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        text = "<think>Reasoning here</think>The answer is 42."
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "Reasoning here")
        self.assertEqual(result.normal_text, "The answer is 42.")

    def test_force_nonempty_content_truncated_reasoning(self):
        """Test force_nonempty_content with truncated reasoning (no end token)."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        text = "<think>Truncated reasoning without end token"
        result = detector.detect_and_parse(text)
        # Truncated reasoning has no normal_text, so swap should occur
        self.assertEqual(result.normal_text, "Truncated reasoning without end token")
        self.assertEqual(result.reasoning_text, "")

    def test_streaming_truncated_reasoning_reclassified_on_finish(self):
        """force_nonempty_content: truncated reasoning (no think_end) is flushed
        as normal_text when the stream ends, so streaming content is non-empty."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        detector.parse_streaming_increment(detector.think_start_token)
        detector.parse_streaming_increment("reasoning part one")
        detector.parse_streaming_increment(" more reasoning")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "")
        self.assertEqual(end.normal_text, "reasoning part one more reasoning")

    def test_streaming_tool_start_ends_reasoning_and_noops_finish(self):
        """tool_start_token interrupts reasoning; finish() then no-ops because
        _in_reasoning is already False."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        detector.parse_streaming_increment(detector.think_start_token)
        detector.parse_streaming_increment("reasoning here")
        result = detector.parse_streaming_increment(detector.tool_start_token + "payload")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, detector.tool_start_token + "payload")
        self.assertFalse(detector._in_reasoning)
        end = detector.finish()
        self.assertEqual(end.normal_text, "")

    def test_streaming_truncated_no_stream_reasoning_strips_think_start(self):
        """force_nonempty_content + stream_reasoning=False: the opening think
        token must not leak into content when truncation is flushed on finish.

        Regression: with stream_reasoning=False the base parse_streaming_increment
        never clears _buffer, so the stripped think_start survives in _buffer and
        finish() would prepend it to the reclassified content."""
        detector = Nemotron3Detector(force_nonempty_content=True, stream_reasoning=False)
        detector.parse_streaming_increment(detector.think_start_token)
        detector.parse_streaming_increment("hidden reasoning")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "")
        self.assertEqual(end.normal_text, "hidden reasoning")
        self.assertNotIn(detector.think_start_token, end.normal_text)


class TestReasoningParser(unittest.TestCase):
    def test_parse_non_stream(self):
        """Test non-streaming parsing."""
        parser = ReasoningParser("nemotron_3")
        reasoning, normal = parser.parse_non_stream("<think>Let me think</think>The answer is 42.")
        self.assertEqual(reasoning, "Let me think")
        self.assertEqual(normal, "The answer is 42.")

    def test_parse_non_stream_preserves_payload_whitespace(self):
        """Non-streaming parsing must not rewrite text inside or after reasoning."""
        parser = ReasoningParser("nemotron_3")
        reasoning, normal = parser.parse_non_stream(
            "<think>\nLet me think\n</think>\n\nThe answer is 42.\n"
        )
        self.assertEqual(reasoning, "\nLet me think\n")
        self.assertEqual(normal, "\n\nThe answer is 42.\n")

    def test_parse_non_stream_strips_repeated_leading_start_tokens(self):
        """Repeated leading start tokens are markers, not reasoning payload."""
        parser = ReasoningParser("nemotron_3")
        reasoning, normal = parser.parse_non_stream(
            "<think><think>Let me think</think>The answer is 42."
        )
        self.assertEqual(reasoning, "Let me think")
        self.assertEqual(normal, "The answer is 42.")

    def test_parse_stream_chunk_preserves_payload_whitespace(self):
        """Streaming parsing preserves the same generated payload whitespace."""
        parser = ReasoningParser("nemotron_3")
        reasoning, normal = parser.parse_stream_chunk("<think>")
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "")

        reasoning, normal = parser.parse_stream_chunk(
            "\nLet me think\n</think>\n\nThe answer is 42.\n"
        )
        self.assertEqual(reasoning, "\nLet me think\n")
        self.assertEqual(normal, "\n\nThe answer is 42.\n")

    def test_parse_stream_chunk(self):
        """Test streaming chunk parsing."""
        parser = ReasoningParser("nemotron_3")

        # First chunk with start token
        reasoning, normal = parser.parse_stream_chunk("<think>")
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "")

        # Second chunk with reasoning content
        reasoning, normal = parser.parse_stream_chunk("thinking...")
        self.assertEqual(reasoning, "thinking...")
        self.assertEqual(normal, "")

        # Third chunk with end token and normal text
        reasoning, normal = parser.parse_stream_chunk("</think>answer")
        self.assertEqual(reasoning, "")  # Buffer cleared when end token processed
        self.assertEqual(normal, "answer")

    def test_tool_interruption(self):
        """Test tool interruption through ReasoningParser API."""
        parser = ReasoningParser("nemotron_3")

        # Non-streaming: tool interrupt
        reasoning, normal = parser.parse_non_stream("<think>thinking<tool_call>tool call")
        self.assertEqual(reasoning, "thinking")
        self.assertEqual(normal, "<tool_call>tool call")

        # Streaming: tool interrupt
        parser = ReasoningParser("nemotron_3")
        chunks = ["<think>", "reasoning", "<tool_call>", "tool args"]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            if reasoning:
                all_reasoning += reasoning
            if normal:
                all_normal += normal

        self.assertEqual(all_reasoning, "reasoning")
        self.assertEqual(all_normal, "<tool_call>tool args")


class TestIntegrationScenarios(unittest.TestCase):
    """Integration tests for realistic usage scenarios."""

    def test_empty_reasoning_blocks(self):
        """Test handling of empty reasoning blocks."""
        parser = ReasoningParser("nemotron_3")
        text = "<think></think>Just the answer."

        reasoning, normal = parser.parse_non_stream(text)
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "Just the answer.")

    def test_forced_reasoning_complete_response(self):
        """Test complete forced-reasoning response parsing."""
        parser = ReasoningParser("nemotron_3", force_reasoning=True)
        text = "Let me solve this step by step. The equation is x + 2 = 5. Subtracting 2 from both sides gives x = 3.</think>The solution is x = 3."

        reasoning, normal = parser.parse_non_stream(text)
        self.assertIn("step by step", reasoning)
        self.assertIn("x = 3", reasoning)
        self.assertEqual(normal, "The solution is x = 3.")

    def test_forced_reasoning_streaming_scenario(self):
        """Test forced-reasoning streaming scenario."""
        parser = ReasoningParser("nemotron_3", force_reasoning=True)

        chunks = [
            "I need to analyze",
            " this problem carefully.",
            " Let me break it down.",
            "</think>",
            "The final answer is 42.",
        ]

        all_reasoning = ""
        all_normal = ""

        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            all_reasoning += reasoning
            all_normal += normal

        self.assertIn("analyze", all_reasoning)
        self.assertIn("break it down", all_reasoning)
        self.assertIn("final answer", all_normal)


class TestBufferLossBugFix(unittest.TestCase):
    """Test cases for the buffer loss bug fix in parse_streaming_increment."""

    def test_partial_end_tag_buffer_loss_bug(self):
        """
        Test the bug where partial end tag fragments are lost when followed by normal text.

        Bug scenario:
        1. _in_reasoning is False
        2. new_text is "</" (part of closing thinking tag)
        3. Fragment is stored in buffer and empty string is returned
        4. Next step: new_text is "answer", _in_reasoning still False
        5. Buffer is cleared and "answer" is returned directly
        6. The "</" from previous step is lost

        This test verifies the fix where the return was changed from:
        return StreamingParseResult(normal_text=new_text)
        to:
        return StreamingParseResult(normal_text=current_text)
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Step 1: Send partial end tag when not in reasoning mode
        # This should be buffered since it could be start of "</think>"
        result1 = detector.parse_streaming_increment("</")
        self.assertEqual(result1.normal_text, "")
        self.assertEqual(result1.reasoning_text, "")

        # Step 2: Send normal text that doesn't complete the end tag
        # Before fix: would return only "answer", losing the "</"
        # After fix: should return the complete buffered content "</answer"
        result2 = detector.parse_streaming_increment("answer")
        self.assertEqual(result2.normal_text, "</answer")
        self.assertEqual(result2.reasoning_text, "")

    def test_partial_end_tag_in_reasoning_mode(self):
        """
        Test partial end tag handling when already in reasoning mode.
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Enter reasoning mode
        detector.parse_streaming_increment("<think>")
        detector.parse_streaming_increment("some reasoning")

        # Send partial end tag
        result1 = detector.parse_streaming_increment("</")
        self.assertEqual(result1.normal_text, "")
        self.assertEqual(result1.reasoning_text, "")

        # Complete the end tag with normal text
        result2 = detector.parse_streaming_increment("think>normal text")
        self.assertEqual(result2.normal_text, "normal text")
        # The reasoning text should be empty since buffer was cleared when end tag was processed
        self.assertEqual(result2.reasoning_text, "")

    def test_edge_case_exact_token_match(self):
        """
        Test edge case where buffer content exactly matches a token.
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Build up the exact start token character by character
        detector.parse_streaming_increment("<")
        detector.parse_streaming_increment("t")
        detector.parse_streaming_increment("h")
        detector.parse_streaming_increment("i")
        detector.parse_streaming_increment("n")
        result = detector.parse_streaming_increment("k>")

        # Should enter reasoning mode
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")
        self.assertTrue(detector._in_reasoning)
        self.assertTrue(detector.stripped_think_start)


class TestStreamingChunkSizeInvariance(unittest.TestCase):
    """Accumulated (reasoning, normal) output must not depend on how the decode
    steps happen to batch tokens, and must match one-shot detect_and_parse.

    Speculative decoding and stream_interval > 1 deliver multiple tokens per
    step, which splits multi-character tokens like `</think>` across chunk
    boundaries. The two `_is_chunk_dependent` tests pin known exceptions.
    """

    CHUNK_SIZES = [1, 2, 3, 5, 7, 11, 23, 1000]

    def _feed(self, detector, text, chunk_size):
        reasoning = normal = ""
        for i in range(0, len(text), chunk_size):
            result = detector.parse_streaming_increment(text[i : i + chunk_size])
            reasoning += result.reasoning_text
            normal += result.normal_text
        result = detector.finish()
        return reasoning + result.reasoning_text, normal + result.normal_text

    def _assert_invariant(self, make_detector, text, expected):
        for chunk_size in self.CHUNK_SIZES:
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(self._feed(make_detector(), text, chunk_size), expected)
        one_shot = make_detector().detect_and_parse(text)
        self.assertEqual((one_shot.reasoning_text, one_shot.normal_text), expected)

    def test_think_end_split_across_chunks(self):
        """`</think>` straddling a chunk boundary must still end the block."""
        self._assert_invariant(
            ForcedReasoningNemotron3Detector,
            "<think>abc reasoning</think>normal text",
            ("abc reasoning", "normal text"),
        )

    def test_think_end_split_buffered_mode(self):
        self._assert_invariant(
            lambda: ForcedReasoningNemotron3Detector(stream_reasoning=False),
            "<think>abc reasoning</think>normal text",
            ("abc reasoning", "normal text"),
        )

    def test_literal_angle_bracket_in_reasoning_is_not_swallowed(self):
        self._assert_invariant(
            ForcedReasoningNemotron3Detector,
            "<think>a < b</think>tail",
            ("a < b", "tail"),
        )

    def test_reasoning_truncated_mid_partial_token(self):
        """Reasoning that happens to end in a `</think>` prefix must keep those
        characters: the holdback exists to recombine them with the next chunk, so
        a stream that ends first must flush rather than swallow them."""
        for chunk_size in self.CHUNK_SIZES:
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(
                    self._feed(
                        ForcedReasoningNemotron3Detector(), "<think>compare a <", chunk_size
                    ),
                    ("compare a <", ""),
                )

    def test_normal_text_ending_in_token_prefix_survives(self):
        """Content after the reasoning block that happens to end in a `</think>`
        prefix is buffered by the prefix check; the stream ending must flush it."""
        for text in ("<think>a</think>b<", "<think>a</think>b</thi"):
            expected = (
                text.split("</think>", 1)[0].removeprefix("<think>"),
                text.split("</think>", 1)[1],
            )
            for chunk_size in self.CHUNK_SIZES:
                with self.subTest(text=text, chunk_size=chunk_size):
                    self.assertEqual(
                        self._feed(ForcedReasoningNemotron3Detector(), text, chunk_size), expected
                    )

    def test_tool_start_before_think_end_ends_reasoning(self):
        """A tool call opened inside the think block, with the think end after it,
        must end reasoning at the tool marker at every chunk width and one-shot,
        where the grammar also ends it; it must not turn into reasoning text."""
        tool_call = '<tool_call>{"x":1}</tool_call>'
        self._assert_invariant(
            Nemotron3Detector,
            f"<think>thinking{tool_call}</think>answer",
            ("thinking", f"{tool_call}</think>answer"),
        )

    def test_text_before_think_token_is_chunk_dependent(self):
        """Accepted divergence, inherited from main: text before `<think>` lands
        in reasoning or content depending on where the chunk boundary falls."""
        text = "lead<think>r</think>tail"
        variants = {
            self._feed(Nemotron3Detector(), text, chunk_size) for chunk_size in self.CHUNK_SIZES
        }

        self.assertEqual(
            variants,
            {("r", "leadtail"), ("", text), ("leadr", "tail")},
        )
        # And the non-streaming path produces yet a fourth split.
        one_shot = Nemotron3Detector().detect_and_parse(text)
        self.assertEqual((one_shot.reasoning_text, one_shot.normal_text), ("lead<think>r", "tail"))


class TestReasoningParserAdvanced(unittest.TestCase):
    """Additional tests for ReasoningParser init edge cases."""

    def test_force_nonempty_content_via_chat_template_kwargs(self):
        """Test that force_nonempty_content is passed via chat_template_kwargs."""
        from loopsgl.entrypoints.openai.protocol import (
            ChatCompletionMessageUserParam,
            ChatCompletionRequest,
        )

        request = ChatCompletionRequest(
            model="test",
            messages=[
                ChatCompletionMessageUserParam(role="user", content="Hi"),
            ],
            chat_template_kwargs={"force_nonempty_content": True},
        )
        parser = ReasoningParser("nemotron_3", request=request)
        self.assertTrue(parser.detector._force_nonempty_content)


class TestContinueFinalMessage(unittest.TestCase):
    """Test continue_final_message mode for BaseReasoningFormatDetector."""

    def test_continue_with_think_start_in_previous(self):
        """Test that previous_content with <think> sets _in_reasoning=True."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="<think>some reasoning",
        )
        self.assertTrue(detector._in_reasoning)
        self.assertEqual(detector.previous_count, len("<think>some reasoning"))

    def test_continue_with_think_end_in_previous(self):
        """Test that previous_content with </think> sets _in_reasoning=False."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=True,
            continue_final_message=True,
            previous_content="<think>done</think>normal",
        )
        # think_end_token in previous → _in_reasoning = False
        self.assertFalse(detector._in_reasoning)

    def test_continue_detect_parse_with_end_in_previous(self):
        """Test detect_and_parse when think_end_token is in previous_content only.
        This covers the branch where think_end is NOT in current text
        but IS in previous_content, so output is treated as normal_text."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=True,
            continue_final_message=True,
            previous_content="<think>reasoning</think>",
        )
        # _in_reasoning is False (think_end in previous)
        # But force_reasoning was True → detect_and_parse still enters the
        # reasoning path because think_start is in previous_content.
        # However, since _in_reasoning=False and no think_start in new text,
        # it returns normal_text directly.
        result = detector.detect_and_parse("new content here")
        self.assertEqual(result.normal_text, "new content here")

    def test_continue_end_in_previous_new_text_has_start_but_no_end(self):
        """Test: think_end in previous, new text has think_start but no think_end.
        This produces: in_reasoning=True (from think_start in text),
        think_end NOT in processed_text, think_end IN previous_content,
        so it falls through to the else branch that returns normal_text."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="earlier <think>old</think>old answer",
        )
        # _in_reasoning = False (think_end in previous overrides)
        self.assertFalse(detector._in_reasoning)
        # New text has <think> (triggers in_reasoning) but no </think>
        # think_end IS in previous_content → skips the truncated-reasoning branch
        # think_end NOT in processed_text → falls to else that returns normal_text
        result = detector.detect_and_parse("<think>continuing reasoning")
        self.assertEqual(result.normal_text, "continuing reasoning")
        self.assertEqual(result.reasoning_text, "")

    def test_continue_detect_parse_think_start_in_prev_but_end_also_in_prev(self):
        """Test detect_and_parse where both think tokens are in previous,
        and new text contains <think> to re-enter reasoning."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="<think>old reasoning</think>old answer",
        )
        # _in_reasoning = False (end token in previous overrides start)
        self.assertFalse(detector._in_reasoning)
        # New text starts a fresh reasoning block
        result = detector.detect_and_parse("<think>new reasoning</think>new answer")
        self.assertEqual(result.reasoning_text, "new reasoning")
        self.assertEqual(result.normal_text, "new answer")


if __name__ == "__main__":
    unittest.main()
