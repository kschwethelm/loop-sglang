# Adapted from SGLang main (commit 833eee7): test/registered/unit/entrypoints/openai/test_protocol.py,
# test/registered/unit/entrypoints/openai/test_serving_chat.py and
# test/registered/unit/managers/test_validate_input_length.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: tests of fields, models and serving paths that are not ported, the content-hash
# check, audio parts, multimodal models, input truncation of multimodal and block-bidirectional
# prompts, and the scheduler-side length check.
# Global context: the request's effective_max_tokens
# stands for the max_new_tokens of SGLang's to_sampling_params; OpenAIServingChat runs on a stub
# tokenizer manager whose server_args stand for SGLang's get_model() and get_serving(); tests use
# unittest.TestCase for CustomTestCase.
# Added: the developer and list-content message tests, the unsupported-option tests and the
# prompt-encoding tests and the rendering tests.
# The streaming error type and auto-truncate behaviour over HTTP are tested in test_http_server.py.
"""Unit tests for the chat-completion request model and its validation."""

import asyncio
import json
import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch
from loopsgl.entrypoints.openai.protocol import OPENAI_MAX_N, ChatCompletionRequest, StreamOptions
from loopsgl.entrypoints.openai.serving_chat import OpenAIServingChat, normalize_tool_content
from loopsgl.entrypoints.openai.usage_processor import UsageProcessor
from loopsgl.managers.utils import get_input_length_error, truncate_input_ids
from pydantic import ValidationError


def _chat(**server_options) -> OpenAIServingChat:
    server_args = SimpleNamespace(
        tool_call_parser=None,
        reasoning_parser=None,
        default_chat_template_kwargs=None,
        max_seq_len=128,
        trust_request_chat_template=False,
        allow_auto_truncate=False,
        enable_cache_report=False,
        get_default_sampling_params=dict,
        hf_config=SimpleNamespace(architectures=[]),
        model_config=SimpleNamespace(vocab_size=32000),
    )
    for name, value in server_options.items():
        setattr(server_args, name, value)
    tokenizer_manager = SimpleNamespace(
        server_args=server_args,
        tokenizer=SimpleNamespace(chat_template=None),
        send_request=AsyncMock(),
    )
    return OpenAIServingChat(tokenizer_manager)


class TestChatCompletionRequest(unittest.TestCase):
    """Test ChatCompletionRequest protocol model"""

    def _chat_request(self, **params):
        return ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "Hello"}],
            **params,
        )

    def _assert_rejected_field(self, field, **params):
        with self.assertRaises(ValidationError) as ctx:
            self._chat_request(**params)
        self.assertEqual([error["loc"] for error in ctx.exception.errors()], [(field,)])

    def test_chat_completion_rejects_thinking_parts_outside_assistant(self):
        """Bug regression: adding the thinking part to the SHARED content-part
        union silently widened acceptance to every role (user/system/tool) and
        every model family, where downstream templates cannot render it —
        replacing the previous clean 422 with template-dependent behavior."""
        for role in ("user", "system", "tool", "developer"):
            with self.subTest(role=role), self.assertRaises(ValidationError):
                ChatCompletionRequest(
                    model="test-model",
                    messages=[
                        {
                            "role": role,
                            "content": [{"type": "thinking", "thinking": "x"}],
                        }
                    ],
                )

    def test_image_detail_default_is_auto(self):
        """Clients send detail="default"; it must parse as auto instead of a 400."""
        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:,", "detail": "default"},
                        }
                    ],
                }
            ],
        )
        self.assertEqual(request.messages[0].content[0].image_url.detail, "auto")

    def test_image_url_may_be_a_bare_string(self):
        url = "https://example.com/a.png"
        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": url}],
                },
            ],
        )
        self.assertEqual(request.messages[0].content[0].image_url.url, url)

    def test_developer_role_and_list_content(self):
        """Developer messages and text content parts validate for every role."""
        parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                {"role": "Developer", "content": parts},
                {"role": "system", "content": parts},
                {"role": "user", "content": parts},
                {"role": "assistant", "content": parts},
                {"role": "tool", "content": parts, "tool_call_id": "call_0"},
            ],
        )
        self.assertEqual(
            [message.role for message in request.messages],
            ["developer", "system", "user", "assistant", "tool"],
        )
        for message in request.messages:
            self.assertEqual([part.text for part in message.content], ["a", "b"])

    def test_zero_output_limits_preserve_precedence(self):
        """An explicit zero completion limit must survive request conversion."""
        for params, expected in (
            ({}, None),
            ({"max_tokens": None, "max_completion_tokens": None}, None),
            ({"max_tokens": 0}, 0),
            ({"max_completion_tokens": 0}, 0),
            ({"max_tokens": 5, "max_completion_tokens": 0}, 0),
            ({"max_tokens": 0, "max_completion_tokens": 5}, 5),
            ({"max_tokens": 5, "max_completion_tokens": None}, 5),
        ):
            with self.subTest(params=params):
                request = ChatCompletionRequest(
                    model="test-model", messages=[{"role": "user", "content": "Hello"}], **params
                )
                self.assertEqual(request.effective_max_tokens, expected)

    def test_out_of_range_sampling_params_are_rejected(self):
        """Out-of-range sampling values previously passed validation."""
        for field, value in (
            ("n", -1),
            ("n", 0),
            ("n", OPENAI_MAX_N + 1),
            ("top_logprobs", -1),
        ):
            with self.subTest(field=field, value=value):
                self._assert_rejected_field(field, **{field: value}, logprobs=True)

    def test_invalid_output_limits_are_rejected(self):
        """Invalid limits must not be hidden by precedence or coerced from booleans."""
        for params, field in (
            ({"max_tokens": -1}, "max_tokens"),
            ({"max_completion_tokens": -1}, "max_completion_tokens"),
            ({"max_tokens": -1, "max_completion_tokens": 1}, "max_tokens"),
            ({"max_tokens": False}, "max_tokens"),
            ({"max_tokens": True}, "max_tokens"),
            (
                {"max_tokens": 5, "max_completion_tokens": False},
                "max_completion_tokens",
            ),
        ):
            with self.subTest(params=params):
                self._assert_rejected_field(field, **params)


class TestServingChatValidation(unittest.TestCase):
    def _request(self, **params):
        return ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "hi"}], **params
        )

    def test_text_only_model_rejects_media_before_generation(self):
        media_parts = {
            "image_url": {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png"},
            },
            "video_url": {
                "type": "video_url",
                "video_url": {"url": "https://example.com/video.mp4"},
            },
            "audio_url": {
                "type": "audio_url",
                "audio_url": {"url": "https://example.com/audio.wav"},
            },
        }

        chat = _chat()
        for media_type, media_part in media_parts.items():
            with self.subTest(media_type=media_type):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                media_part,
                            ],
                        }
                    ],
                )
                response = asyncio.run(chat.handle_request(request, None))
                error = json.loads(response.body)
                self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
                self.assertEqual(error["type"], "BadRequestError")
                self.assertIn(media_type, error["message"])
        chat.tokenizer_manager.send_request.assert_not_called()

    def test_unsupported_options_are_rejected_before_generation(self):
        chat = _chat()
        for params, message in (
            ({"n": 2}, "n > 1 is not supported."),
            ({"presence_penalty": 0.5}, "presence_penalty is not supported."),
            ({"frequency_penalty": -0.5}, "frequency_penalty is not supported."),
            (
                {"n": 2, "presence_penalty": 0.5},
                "n > 1, presence_penalty are not supported.",
            ),
            ({"logit_bias": {"5": 1.0}}, "logit_bias is not supported."),
            ({"response_format": {"type": "json_object"}}, "response_format is not supported."),
            ({"min_p": 0.1}, "min_p is not supported."),
            ({"repetition_penalty": 1.1}, "repetition_penalty is not supported."),
            ({"min_tokens": 2}, "min_tokens is not supported."),
            ({"regex": "a+", "ebnf": "root ::= 'a'"}, "regex, ebnf are not supported."),
            ({"stop_token_ids": [5]}, "stop_token_ids is not supported."),
            ({"stop_regex": "a+"}, "stop_regex is not supported."),
            ({"continue_final_message": True}, "continue_final_message is not supported."),
            ({"return_hidden_states": True}, "return_hidden_states is not supported."),
            ({"lora_path": "adapter"}, "lora_path is not supported."),
            ({"rid": "request"}, "rid is not supported."),
            ({"priority": 1}, "priority is not supported."),
            ({"bootstrap_host": "host"}, "bootstrap_host is not supported."),
            (
                {"chat_template_kwargs": {"chat_template": "{{ messages }}"}},
                "Request-supplied chat_template is not allowed. Start the server "
                "with --trust-request-chat-template to permit it.",
            ),
        ):
            with self.subTest(params=params):
                response = asyncio.run(chat.handle_request(self._request(**params), None))
                error = json.loads(response.body)
                self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
                self.assertEqual(error["message"], message)
        chat.tokenizer_manager.send_request.assert_not_called()

    def test_default_options_are_accepted(self):
        chat = _chat()
        for params in (
            {},
            {"n": 1, "logprobs": False, "top_logprobs": 3, "seed": 5},
            {"logprobs": True, "top_logprobs": 2},
            {"presence_penalty": 0.0, "frequency_penalty": 0.0},
            {"parallel_tool_calls": False},
            {"logit_bias": {}, "response_format": {"type": "text"}},
            {"min_p": 0.0, "repetition_penalty": 1.0, "min_tokens": 0, "stop_token_ids": []},
            {"user": "user-1", "skip_special_tokens": False},
        ):
            with self.subTest(params=params):
                self.assertIsNone(chat._validate_request(self._request(**params)))

    def test_validate_request_bounds_top_logprobs_to_vocab(self):
        """top_logprobs outside [0, vocab_size] must be a 400, not a topk that
        kills the scheduler."""
        chat = _chat()
        for top_logprobs, ok in ((32001, False), (0, True), (32000, True)):
            with self.subTest(top_logprobs=top_logprobs):
                error = chat._validate_request(
                    self._request(logprobs=True, top_logprobs=top_logprobs)
                )
                self.assertEqual(
                    error,
                    None if ok else f"top_logprobs must be in [0, 32000], got {top_logprobs}.",
                )

    def test_output_limit_precedence_preserves_zero_during_validation(self):
        """A zero completion limit must not fall back during context validation."""
        chat = _chat(max_seq_len=4)
        zero_limit = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hello"}],
            max_completion_tokens=0,
            max_tokens=5,
        )
        self.assertIsNone(chat._validate_request(zero_limit))

        excessive_limit = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hello"}],
            max_completion_tokens=5,
            max_tokens=0,
        )
        self.assertIn("too large", chat._validate_request(excessive_limit))

    def test_output_limit_boundary_and_auto_truncate_during_validation(self):
        """Only a limit above the context length is rejected, unless auto-truncating."""
        messages = [{"role": "user", "content": "Hello"}]
        chat = _chat(max_seq_len=4)
        at_limit = ChatCompletionRequest(model="x", messages=messages, max_completion_tokens=4)
        self.assertIsNone(chat._validate_request(at_limit))

        above_limit = ChatCompletionRequest(model="x", messages=messages, max_completion_tokens=5)
        self.assertIsNotNone(chat._validate_request(above_limit))
        chat = _chat(max_seq_len=4, allow_auto_truncate=True)
        self.assertIsNone(chat._validate_request(above_limit))


class TestRequestChatTemplateTrustGate(unittest.TestCase):
    def _request(self, **kwargs):
        return ChatCompletionRequest(
            model="test-model", messages=[{"role": "user", "content": "hi"}], **kwargs
        )

    def test_rejected_by_default(self):
        chat = _chat()
        for template in ("{{ messages }}", "", None):
            with self.subTest(template=template):
                error = chat._validate_request(
                    self._request(chat_template_kwargs={"chat_template": template})
                )
                self.assertIn("--trust-request-chat-template", error)

    def test_allowed_when_trusted(self):
        chat = _chat(trust_request_chat_template=True)
        self.assertIsNone(
            chat._validate_request(
                self._request(chat_template_kwargs={"chat_template": "{{ messages }}"})
            )
        )


class TestChatPromptEncoding(unittest.TestCase):
    def _convert(self, auto_bos: bool):
        tokenizer = Mock(chat_template=None)
        tokenizer.encode.side_effect = lambda text, **kwargs: (
            ([1] if auto_bos and kwargs.get("add_special_tokens", True) else [])
            + [7] * len(text.split())
        )
        tokenizer.apply_chat_template.return_value = "<s> user hi"
        chat = _chat()
        chat.tokenizer_manager.new_request = Mock(return_value=3)
        chat.tokenizer_manager.tokenizer = tokenizer
        chat.__init__(chat.tokenizer_manager)
        request = ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "hi"}])
        adapted, _ = chat._convert_to_internal_request(request)
        return adapted, tokenizer

    def test_prompt_is_sent_as_token_ids(self):
        adapted, tokenizer = self._convert(auto_bos=False)
        self.assertIsNone(adapted.text)
        self.assertEqual(adapted.input_ids, [7, 7, 7])
        self.assertEqual(tokenizer.encode.call_args.kwargs, {})
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["tokenize"])

    def test_tokenizer_that_adds_bos_does_not_double_it(self):
        """A rendered template already holds its special tokens."""
        adapted, tokenizer = self._convert(auto_bos=True)
        self.assertEqual(adapted.input_ids, [7, 7, 7])
        self.assertEqual(tokenizer.encode.call_args.kwargs, {"add_special_tokens": False})


class TestNormalizeToolContent(unittest.TestCase):
    """Unit tests for normalize_tool_content()."""

    def test_multiple_text_parts_joined(self):
        result = normalize_tool_content(
            "tool",
            [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}],
        )
        self.assertEqual(result, "hello world")

    def test_non_text_part_list_preserved(self):
        content = [{"name": "func", "output": "result"}]
        result = normalize_tool_content("tool", content)
        self.assertIs(result, content)


class TestValidateInputLength(unittest.TestCase):
    def test_rejection_uses_openai_context_length_wording(self):
        msg = get_input_length_error(1500, max_req_input_len=1018)
        self.assertIn(
            "Input length (1500 tokens) exceeds the maximum allowed length (1018 tokens).",
            msg,
        )
        self.assertIn("This model's maximum context length is 1018 tokens", msg)
        self.assertIn("--allow-auto-truncate", msg)
        self.assertIsNone(get_input_length_error(1018, max_req_input_len=1018))

    def test_auto_truncate_keeps_the_head(self):
        input_ids = torch.arange(1500, dtype=torch.int32)
        self.assertEqual(truncate_input_ids(input_ids, max_len=1018).tolist(), list(range(1018)))


class TestShouldIncludeUsage(unittest.TestCase):
    def test_explicit_include_usage_overrides_server_default(self):
        from loopsgl.entrypoints.openai.utils import should_include_usage

        for include_usage, server_default, expected in (
            (False, True, False),
            (True, False, True),
            (None, True, True),
            (None, False, False),
        ):
            with self.subTest(include_usage=include_usage, server_default=server_default):
                stream_options = StreamOptions(include_usage=include_usage)
                self.assertEqual(should_include_usage(stream_options, server_default)[0], expected)


class TestChatCompletionRequestReasoning(unittest.TestCase):
    """Reasoning effort and thinking inputs set the thinking template kwargs."""

    def test_chat_completion_reasoning_effort(self):
        """Test chat completion with reasoning effort"""
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning={
                "enabled": True,
                "reasoning_effort": "high",
            },
        )
        self.assertEqual(request.reasoning_effort, "high")
        self.assertEqual(
            request.chat_template_kwargs,
            {"thinking": True, "enable_thinking": True},
        )

    def test_chat_completion_reasoning_effort_none(self):
        """Test reasoning_effort='none' disables thinking"""
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning_effort="none",
        )
        self.assertEqual(request.reasoning_effort, "none")
        self.assertFalse(request.chat_template_kwargs.get("thinking"))
        self.assertFalse(request.chat_template_kwargs.get("enable_thinking"))

    def test_chat_completion_reasoning_effort_none_from_reasoning_dict(self):
        """Test reasoning_effort='none' via nested reasoning dict"""
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning={"effort": "none"},
        )
        self.assertEqual(request.reasoning_effort, "none")
        self.assertFalse(request.chat_template_kwargs.get("thinking"))
        self.assertFalse(request.chat_template_kwargs.get("enable_thinking"))

    def test_reasoning_effort_off_is_the_none_tier(self):
        """Qwen4 documents reasoning_effort="off"; it is accepted wherever an
        effort is, and disables thinking like "none"."""
        messages = [{"role": "user", "content": "Hello"}]
        for body in (
            {"reasoning_effort": "off"},
            {"reasoning": {"effort": "off"}},
            {"thinking": {"effort": "off"}},
        ):
            with self.subTest(**body):
                request = ChatCompletionRequest(model="test-model", messages=messages, **body)
                self.assertEqual(request.reasoning_effort, "none")
                self.assertIs(request.chat_template_kwargs["thinking"], False)
                self.assertIs(request.chat_template_kwargs["enable_thinking"], False)

    def test_chat_completion_reasoning_effort_none_overrides_enabled(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning={"enabled": True, "effort": "none"},
        )
        self.assertEqual(request.reasoning_effort, "none")
        self.assertFalse(request.chat_template_kwargs.get("thinking"))
        self.assertFalse(request.chat_template_kwargs.get("enable_thinking"))

    def test_chat_completion_extended_reasoning_effort_levels(self):
        """Extended effort levels work in both supported request forms."""
        messages = [{"role": "user", "content": "Hello"}]
        for effort in ("xhigh", "ultra", "max"):
            with self.subTest(effort=effort, request_form="top-level"):
                request = ChatCompletionRequest(
                    model="test-model",
                    messages=messages,
                    reasoning_effort=effort,
                )
                self.assertEqual(request.reasoning_effort, effort)

            with self.subTest(effort=effort, request_form="nested"):
                request = ChatCompletionRequest(
                    model="test-model",
                    messages=messages,
                    reasoning={"effort": effort},
                )
                self.assertEqual(request.reasoning_effort, effort)

        # Unknown values still rejected.
        with self.assertRaises(ValidationError):
            ChatCompletionRequest(
                model="test-model",
                messages=messages,
                reasoning_effort="extreme",
            )

    def test_chat_completion_reasoning_effort_is_strictly_validated(self):
        messages = [{"role": "user", "content": "Hello"}]
        for request_kwargs, expected in (
            ({"reasoning_effort": 0.99}, 0.99),
            ({"reasoning": {"effort": 0.0}}, 0.0),
            # numeric strings coerce identically on BOTH request surfaces
            # (the top-level field's lax union already coerced them).
            ({"reasoning": {"effort": "0.5"}}, 0.5),
            ({"reasoning": {"effort": None, "reasoning_effort": 0.4}}, 0.4),
        ):
            request = ChatCompletionRequest(model="test-model", messages=messages, **request_kwargs)
            self.assertEqual(request.reasoning_effort, expected)

        for request_kwargs in (
            {"reasoning_effort": -0.1},
            # 0.99 is the maximum valid effort; 1.0 is out of range.
            {"reasoning_effort": 1.0},
            {"reasoning_effort": 1.1},
            {"reasoning_effort": float("nan")},
            {"reasoning_effort": True},
            {"reasoning_effort": False},
            {"reasoning": {"effort": "invalid"}},
            {"reasoning": {"effort": 1.0}},
            {"reasoning": {"effort": 1.1}},
            {"reasoning": {"effort": "1.5"}},
        ):
            with (
                self.subTest(request_kwargs=request_kwargs),
                self.assertRaises(ValidationError),
            ):
                ChatCompletionRequest(model="test-model", messages=messages, **request_kwargs)

    def test_json_schema_strict_requires_json_boolean(self):
        base_request = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"},
                },
            },
        }

        for strict in (True, False, None):
            with self.subTest(strict=strict):
                response_format = dict(base_request["response_format"])
                response_format["json_schema"] = {
                    **response_format["json_schema"],
                    "strict": strict,
                }
                request = ChatCompletionRequest.model_validate(
                    {**base_request, "response_format": response_format}
                )
                self.assertIs(request.response_format.json_schema.strict, strict)

        for strict in ("yes", "false", 0, 1):
            with self.subTest(strict=strict), self.assertRaises(ValidationError):
                response_format = dict(base_request["response_format"])
                response_format["json_schema"] = {
                    **response_format["json_schema"],
                    "strict": strict,
                }
                ChatCompletionRequest.model_validate(
                    {**base_request, "response_format": response_format}
                )


class TestThinkingObject(unittest.TestCase):
    MESSAGES = [{"role": "user", "content": "hi"}]

    def _request(self, **kwargs):
        return ChatCompletionRequest(model="m", messages=self.MESSAGES, **kwargs)

    def test_disabled_turns_reasoning_off(self):
        request = self._request(thinking={"type": "disabled"})
        self.assertIs(request.chat_template_kwargs["thinking"], False)
        self.assertIs(request.chat_template_kwargs["enable_thinking"], False)

    def test_effort_outranks_reasoning_effort(self):
        request = self._request(
            reasoning_effort="max", thinking={"type": "enabled", "effort": "low"}
        )
        self.assertEqual(request.reasoning_effort, "low")

    def test_effort_outranks_reasoning_object(self):
        request = self._request(reasoning={"effort": "max"}, thinking={"effort": "low"})
        self.assertEqual(request.reasoning_effort, "low")

    def test_disabled_wins_over_an_effort_derived_toggle(self):
        request = self._request(reasoning_effort="high", thinking={"type": "disabled"})
        self.assertIs(request.chat_template_kwargs["thinking"], False)

    def test_invalid_effort_names_the_thinking_field(self):
        with self.assertRaisesRegex(ValidationError, "invalid thinking effort"):
            self._request(thinking={"type": "enabled", "effort": "bogus"})

    def test_adaptive_is_treated_as_enabled(self):
        request = self._request(thinking={"type": "adaptive"})
        self.assertIs(request.chat_template_kwargs["thinking"], True)

    def test_explicit_none_effort_survives_a_thinking_object(self):
        request = self._request(reasoning_effort="none", thinking={"keep": "all"})
        self.assertIs(request.chat_template_kwargs["thinking"], False)


class TestUsageReasoningTokens(unittest.TestCase):
    def test_reasoning_tokens_use_the_openai_field(self):
        """OpenAI clients read reasoning tokens from usage.completion_tokens_details."""
        usage = UsageProcessor.calculate_token_usage(
            prompt_tokens=5, completion_tokens=7, reasoning_tokens=3
        )
        self.assertEqual(usage.completion_tokens_details.reasoning_tokens, 3)
        no_reasoning = UsageProcessor.calculate_token_usage(prompt_tokens=5, completion_tokens=7)
        self.assertEqual(no_reasoning.completion_tokens_details.reasoning_tokens, 0)


class TestStreamingLogprobs(unittest.TestCase):
    """Adapted from SGLang v1.0.1: test/registered/unit/entrypoints/openai/test_serving_chat.py."""

    def _collect(self, chat, text, score, request, patched, replacement):
        content = {
            "text": text,
            "meta_info": {
                "id": "chatcmpl-logprobs",
                "output_token_logprobs": [score],
                "output_top_logprobs": [],
            },
        }
        choice_logprobs = chat._process_response_logprobs(content).model_dump()

        async def _run():
            return [
                json.loads(chunk.removeprefix("data: "))["choices"][0]
                async for chunk in chat._generate_stream_content(
                    content=content,
                    index=0,
                    request=request,
                    created=123,
                    stream_offsets={},
                    reasoning_parser_dict={},
                    parser_dict={},
                    has_tool_calls={},
                    finish_reason_type="stop",
                    choice_logprobs=choice_logprobs,
                    continuous_usage_stats=False,
                    prompt_tokens={0: 5},
                    reasoning_tokens={0: 0},
                    completion_tokens={0: 1},
                )
            ]

        with patch.object(chat, patched, replacement):
            choices = asyncio.run(_run())
        return choices, choice_logprobs

    def _request(self, **params):
        return ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
            logprobs=True,
            **params,
        )

    def test_streaming_logprobs_attached_with_reasoning_parser(self):
        """Logprobs must ride on the reasoning chunk when a reasoning parser is active."""
        chat = _chat()
        chat.reasoning_parser = "qwen3"
        choices, expected = self._collect(
            chat,
            "thinking...",
            (-0.1, 1, "think"),
            self._request(separate_reasoning=True),
            "_process_reasoning_stream",
            lambda *args: ("Let me think", "answer"),
        )
        self.assertEqual(
            [choice["delta"].get("reasoning_content") for choice in choices],
            ["Let me think", None],
        )
        self.assertEqual([choice["logprobs"] for choice in choices], [expected, None])

    def test_streaming_logprobs_flushed_when_tool_parser_buffers_delta(self):
        """Logprobs must be flushed on a standalone chunk when the tool parser emits no delta."""
        chat = _chat()
        chat.tool_call_parser = "hermes"

        async def _empty_tool_stream(*args, **kwargs):
            return
            yield  # make it an async generator

        choices, expected = self._collect(
            chat,
            "(<",
            (-0.3, 9, "(<"),
            self._request(tools=[{"type": "function", "function": {"name": "get_weather"}}]),
            "_process_tool_call_stream",
            _empty_tool_stream,
        )
        self.assertEqual([choice["logprobs"] for choice in choices], [expected])


class TestContinuousUsage(unittest.TestCase):
    def _collect_continuous_usage(self, cached_tokens, enable_cache_report):
        content = {
            "text": "Hello",
            "meta_info": {
                "id": "chatcmpl-cont-usage",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cached_tokens": cached_tokens,
                "finish_reason": {"type": "stop", "matched": None},
            },
            "index": 0,
        }
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
        )
        chat = _chat(enable_cache_report=enable_cache_report)

        async def _collect():
            chunks = []
            async for chunk in chat._generate_stream_content(
                content=content,
                index=0,
                request=req,
                created=123,
                stream_offsets={},
                reasoning_parser_dict={},
                parser_dict={},
                has_tool_calls={},
                finish_reason_type="stop",
                choice_logprobs=None,
                continuous_usage_stats=True,
                prompt_tokens={0: 10},
                reasoning_tokens={0: 0},
                completion_tokens={0: 2},
            ):
                chunks.append(json.loads(chunk.removeprefix("data: ")))
            return chunks

        return [chunk["usage"] for chunk in asyncio.run(_collect()) if chunk.get("usage")]

    def test_continuous_usage_reports_cached_tokens(self):
        """continuous_usage_stats chunks include cached tokens when cache reporting is on."""
        for cached_tokens in (0, 6):
            with self.subTest(cached_tokens=cached_tokens):
                usages = self._collect_continuous_usage(cached_tokens, enable_cache_report=True)
                self.assertTrue(usages, "continuous_usage_stats attached no usage")
                self.assertEqual(usages[0]["prompt_tokens_details"]["cached_tokens"], cached_tokens)

    def test_continuous_usage_omits_cached_tokens_when_report_disabled(self):
        """With cache reporting off, continuous_usage_stats must not leak cached tokens."""
        usages = self._collect_continuous_usage(cached_tokens=6, enable_cache_report=False)
        self.assertTrue(usages, "continuous_usage_stats attached no usage")
        self.assertIsNone(usages[0].get("prompt_tokens_details"))


class TestChatRequestRendering(unittest.TestCase):
    """What the chat handler renders and sends for a request."""

    def _convert(self, messages=None, tool_call_parser="qwen3_coder", **params):
        tokenizer = Mock(chat_template=None)
        tokenizer.encode.side_effect = lambda text, **kwargs: [7] * len(text.split())
        tokenizer.apply_chat_template.return_value = "user hi"
        server_args = SimpleNamespace(
            tool_call_parser=tool_call_parser,
            reasoning_parser=None,
            default_chat_template_kwargs=None,
            get_default_sampling_params=dict,
            hf_config=SimpleNamespace(architectures=[]),
            model_config=SimpleNamespace(vocab_size=16),
            max_seq_len=128,
            trust_request_chat_template=False,
            allow_auto_truncate=False,
        )
        self.tokenizer_manager = SimpleNamespace(
            server_args=server_args, tokenizer=tokenizer, new_request=Mock(return_value=3)
        )
        chat = OpenAIServingChat(self.tokenizer_manager)
        request = ChatCompletionRequest(
            model="x", messages=messages or [{"role": "user", "content": "hi"}], **params
        )
        error = chat._validate_request(request)
        if error:
            return error, tokenizer
        adapted, _ = chat._convert_to_internal_request(request)
        return adapted, tokenizer

    def test_reasoning_effort_reaches_the_template(self):
        adapted, tokenizer = self._convert(reasoning_effort="none")
        kwargs = tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "none")
        self.assertIs(kwargs["enable_thinking"], False)

    def test_input_ids_bypass_the_template(self):
        adapted, tokenizer = self._convert(input_ids=[1, 2, 3])
        self.assertEqual(adapted.input_ids, [1, 2, 3])
        tokenizer.apply_chat_template.assert_not_called()
        error, _ = self._convert(input_ids=[1, 16])
        self.assertEqual(error, "input_ids must contain token IDs within the model vocabulary.")

    def test_special_tokens_are_kept_only_for_tool_calls(self):
        adapted, _ = self._convert()
        self.assertTrue(adapted.sampling_params.skip_special_tokens)
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        adapted, _ = self._convert(tools=tools)
        self.assertFalse(adapted.sampling_params.skip_special_tokens)

    def test_strict_tools_are_rejected_unless_tool_choice_is_none(self):
        """Strict tools return an error regardless of whether a tool-call parser is enabled."""
        function = {"name": "f", "parameters": {"type": "object"}, "strict": True}
        tools = [{"type": "function", "function": function}]
        for parser in ("qwen3_coder", None):
            error, _ = self._convert(tools=tools, tool_call_parser=parser)
            self.assertEqual(
                error,
                "Strict tools need constrained decoding, which is not supported; "
                "leave function.strict unset.",
            )
        adapted, _ = self._convert(tools=tools, tool_choice="none")
        self.assertEqual(adapted.uid, 3)

    def test_invalid_sampling_params_allocate_no_request(self):
        with self.assertRaisesRegex(ValueError, "stop strings"):
            self._convert(stop=["a"] * 33)
        self.tokenizer_manager.new_request.assert_not_called()

    def test_final_assistant_message_is_rendered_as_a_user_message(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "partial"},
        ]
        _, tokenizer = self._convert(messages=messages)
        rendered = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(rendered[-1], {"role": "user", "content": "partial"})
        messages[-1]["reasoning_content"] = "plan"
        _, tokenizer = self._convert(messages=messages)
        rendered = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(rendered[-1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
