# Adapted from SGLang main (commit 833eee7): python/sglang/srt/entrypoints/openai/serving_chat.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: generation outputs are StrOutput replies, adapted to SGLang's incremental
# output dicts by OpenAIServingBase._generate_request, and replies carry the loop steps of their
# text when the request asks for them.
# Removed features: n > 1, presence and frequency penalties, logit_bias,
# response_format, min_p, repetition_penalty, min_tokens, grammar constraints, stop token IDs and
# regexes, hidden states, routed experts, token IDs, meta info, sglext, cached-token and
# speculative-decoding details, sampling masks, LoRA adapters, sessions, custom logit
# processors, watermarks, multimodal content and controls, request IDs, cache salts, priorities,
# PD and DP routing and continue_final_message (requests that set any of them are rejected),
# conversation templates, custom chat encodings other than Inkling 2's (added from SGLang
# v1.0.1), response templates, template-detected reasoning configuration, tool-result
# reordering, error aborts with a status code, model-specific request normalization and
# reasoning effort, the inline Qwen4 think splitter, tool_choice "required" and
# named tools (with the JSON-array parser and the constraints they need), message-level tools,
# lossy tokenizers that are encoded straight to IDs, Python chat templates, parallel prompt
# encoding and the render cache.

from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from typing import TYPE_CHECKING, Any, AsyncGenerator, Optional, Sequence

import jinja2
import orjson
from fastapi.responses import JSONResponse, StreamingResponse
from jsonschema import Draft202012Validator, SchemaError

from loopsgl.core import SamplingParams
from loopsgl.entrypoints.openai import chat_encoding, chat_encoding_adapters
from loopsgl.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatCompletionTokenLogprob,
    ChatMessage,
    ChoiceLogprobs,
    DeltaMessage,
    ErrorResponse,
    FunctionResponse,
    MessageProcessingResult,
    PDRoutingFields,
    PromptTokensDetails,
    Tool,
    ToolCall,
    ToolCallProcessingResult,
    ToolChoice,
    TopLogprob,
)
from loopsgl.entrypoints.openai.serving_base import OpenAIServingBase
from loopsgl.entrypoints.openai.sse_utils import build_sse_content
from loopsgl.entrypoints.openai.usage_processor import UsageProcessor
from loopsgl.entrypoints.openai.utils import (
    is_byte_level_tokenizer,
    should_include_usage,
    token_id_to_bytes,
)
from loopsgl.function_call.core_types import ToolCallItem, ToolCallParseError
from loopsgl.function_call.function_call_parser import FunctionCallParser
from loopsgl.function_call.utils import (
    hoist_json_schema_defs,
    normalize_json_schema_types,
    without_schema_identifiers,
)
from loopsgl.managers.io_struct import GenerateReqInput
from loopsgl.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    process_content_for_template_format,
)
from loopsgl.parser.reasoning_parser import ReasoningParser

if TYPE_CHECKING:
    from fastapi import Request

    from loopsgl.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

_CHAT_TEMPLATE_CLIENT_ERRORS: tuple[type[BaseException], ...] = (
    jinja2.TemplateError,
    TypeError,
)


_MEDIA_CONTENT_PART_TYPES = frozenset({"image_url", "video_url", "audio_url"})

_OPENAI_DEFAULT_SAMPLING_PARAMS = ChatCompletionRequest.__private_attributes__[
    "_DEFAULT_SAMPLING_PARAMS"
].get_default()

# Removed features: request fields that SGLang applies and loopsgl cannot honour, each with the
# values that leave a request unchanged. A request that sets another value is rejected.
_UNSUPPORTED_CHAT_FIELDS: dict[str, tuple[Any, ...]] = {
    "logit_bias": (None, {}),
    "return_hidden_states": (False,),
    "return_routed_experts": (False,),
    "return_cached_tokens_details": (False,),
    "return_spec_tokens_details": (False,),
    "return_prompt_token_ids": (False,),
    "return_token_ids": (False,),
    "return_meta_info": (False,),
    "return_input_ids_in_sglext": (False,),
    "return_output_ids_in_sglext": (False,),
    "return_sampling_mask": (False,),
    "sampling_logprobs_mode": (None,),
    "return_flat_raw_output_top_logprobs": (False,),
    "return_flat_raw_sampling_mask": (False,),
    "min_p": (None, 0.0),
    "min_tokens": (0,),
    "regex": (None,),
    "ebnf": (None,),
    "repetition_penalty": (None, 1.0),
    "stop_token_ids": (None, []),
    "stop_regex": (None, []),
    "continue_final_message": (False,),
    "lora_path": (None,),
    "session_id": (None,),
    "session_params": (None,),
    "max_dynamic_patch": (None,),
    "use_audio_in_video": (False,),
    "images_config": (None,),
    "video_config": (None,),
    "mm_processor_kwargs": (None,),
    "custom_logit_processor": (None,),
    "custom_params": (None,),
    "watermark": (None,),
    "rid": (None,),
    "extra_key": (None,),
    "cache_salt": (None,),
    "priority": (None,),
    **dict.fromkeys(PDRoutingFields.model_fields, (None,)),
}


class _ClosingStreamingResponse(StreamingResponse):
    """Close the body iterator however streaming ends.

    Starlette leaves the iterator suspended when a send fails, and on ASGI
    spec >= 2.4 it also skips the background task, so nothing would abort the
    request until the generator is garbage collected.
    """

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self.body_iterator.aclose()


def _incomplete_tool_call_indices(parser) -> set[int]:
    detector = getattr(parser, "detector", parser)
    return getattr(detector, "incomplete_tool_call_indices", set())


def normalize_tool_content(role: str, content):
    """Normalize tool message content from OpenAI array format to plain string.

    OpenAI clients may send tool content as a list of content parts
    (e.g. [{"type":"text","text":"..."}]) but most chat templates expect
    a plain string for tool messages. Only flatten when ALL items are
    pure OpenAI text parts; preserve lists containing non-text-type items
    that some templates intentionally iterate over.
    """
    if role != "tool" or not isinstance(content, list):
        return content
    parts = content
    is_openai_text_parts = all(
        (isinstance(p, dict) and p.get("type") == "text") or isinstance(p, str) for p in parts
    )
    if is_openai_text_parts:
        text_parts = [p.get("text", "") if isinstance(p, dict) else p for p in parts]
        return " ".join(text_parts)
    return content


def parse_tool_call_arguments(arguments: str) -> dict[str, Any]:
    """Parse OpenAI tool call arguments for chat templates."""
    try:
        parsed_arguments = orjson.loads(arguments)
    except orjson.JSONDecodeError as exc:
        raise ValueError("Assistant tool call function.arguments must be valid JSON.") from exc

    if not isinstance(parsed_arguments, dict):
        raise ValueError("Assistant tool call function.arguments must be a JSON object.")

    return parsed_arguments


def normalize_assistant_tool_call_arguments(
    message: dict[str, Any], *, strict: bool = True
) -> None:
    """Normalize assistant history tool call arguments in-place."""
    if message.get("role") != "assistant" or not isinstance(message.get("tool_calls"), list):
        return

    for item in message["tool_calls"]:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        if "arguments" in function and isinstance(function["arguments"], str):
            try:
                function["arguments"] = parse_tool_call_arguments(function["arguments"])
            except ValueError:
                if strict:
                    raise


class OpenAIServingChat(OpenAIServingBase):
    """Handler for /v1/chat/completions requests"""

    _default_sampling_params_logged = False

    def __init__(self, tokenizer_manager: TokenizerManager):
        super().__init__(tokenizer_manager)
        server_args = tokenizer_manager.server_args
        self.tool_call_parser = server_args.tool_call_parser
        self.reasoning_parser = server_args.reasoning_parser
        self.default_chat_template_kwargs = server_args.default_chat_template_kwargs or {}
        # Global context: SGLang's TemplateManager detects the content format of the
        # tokenizer's chat template at startup and defaults to "string" without one.
        chat_template = getattr(tokenizer_manager.tokenizer, "chat_template", None)
        self.jinja_template_content_format = (
            detect_jinja_template_content_format(chat_template)
            if isinstance(chat_template, str)
            else "string"
        )
        self._reasoning_detector = None
        if self.reasoning_parser:
            try:
                rp = ReasoningParser(
                    model_type=self.reasoning_parser,
                    stream_reasoning=True,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
                self._reasoning_detector = rp.detector
            except ValueError as e:
                logger.warning(
                    "Failed to initialize reasoning detector for parser '%s': %s",
                    self.reasoning_parser,
                    e,
                )

        # Which Python-based chat encoder (if any) bypasses apply_chat_template.
        self.chat_encoding_spec = self._resolve_chat_encoding_spec()
        self._encoding_adapter = self._build_chat_encoding_adapter()

        # Get default sampling parameters from model's generation config
        self.default_sampling_params = server_args.get_default_sampling_params()
        # Removed features: min_p and repetition_penalty, which loopsgl's sampler does not have.
        unsupported_defaults = {
            name: self.default_sampling_params.pop(name)
            for name in ("min_p", "repetition_penalty")
            if name in self.default_sampling_params
        }
        unsupported_defaults = {
            name: value
            for name, value in unsupported_defaults.items()
            if value != _OPENAI_DEFAULT_SAMPLING_PARAMS[name]
        }
        if unsupported_defaults:
            logger.warning(
                "Ignoring default sampling params from model generation config that are "
                f"not supported: {unsupported_defaults}",
            )
        if self.default_sampling_params and not OpenAIServingChat._default_sampling_params_logged:
            logger.info(
                f"Using default chat sampling params from model generation config: {self.default_sampling_params}",
            )
            OpenAIServingChat._default_sampling_params_logged = True

        # Probe whether ``encode("")`` returns specials. If it does, we must
        # keep ``add_special_tokens=False`` at the chat-template encode site
        # to avoid double BOS; otherwise the kwarg is a no-op and dropping it
        # lets slow tokenizers (e.g. Kimi's TikTokenTokenizer) stay on the
        # fast internal path.
        try:
            self._tokenizer_auto_adds_specials = (
                len(self.tokenizer_manager.tokenizer.encode("")) > 0
            )
        except Exception:
            self._tokenizer_auto_adds_specials = True

    def _resolve_chat_encoding_spec(self) -> str | None:
        """Determine which chat encoding spec to use."""
        return chat_encoding.resolve_chat_encoding_spec(
            hf_config=self.tokenizer_manager.server_args.hf_config
        )

    def _build_chat_encoding_adapter(self) -> Optional[chat_encoding_adapters.ChatEncodingAdapter]:
        if not chat_encoding_adapters.has_chat_encoding_adapter(self.chat_encoding_spec):
            return None
        return chat_encoding_adapters.build_chat_encoding_adapter(
            chat_encoding_adapters.ChatEncodingAdapterContext(
                chat_encoding_spec=self.chat_encoding_spec,
                tokenizer=self.tokenizer_manager.tokenizer,
                reasoning_parser=self.reasoning_parser,
                tool_call_parser=self.tool_call_parser,
                chat_hooks=chat_encoding_adapters.ChatOutputHooks(
                    tool_call_parsing_active=self._tool_call_parsing_active,
                    history_tool_calls_count=self._get_history_tool_calls_cnt,
                    tool_call_id=self._process_tool_call_id,
                ),
                hf_config=self.tokenizer_manager.server_args.hf_config,
                inkling2_tool_call_author_name_mode=(
                    self.tokenizer_manager.server_args.inkling2_tool_call_author_name_mode
                ),
            )
        )

    def _encoding_output(self) -> Optional[chat_encoding_adapters.ChatEncodingOutputAdapter]:
        if self._encoding_adapter is None:
            return None
        return self._encoding_adapter.output

    def _request_id_prefix(self) -> str:
        return "chatcmpl-"

    def _effective_tools(self, request: ChatCompletionRequest) -> list[Tool]:
        return list(request.tools or [])

    def _encode_messages(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: list[dict] | None = None,
    ) -> list[int] | None:
        """Encode messages for custom chat_encoding_spec values.

        Returns prompt_ids if handled, None to use default encoding.
        """
        if self._encoding_adapter is not None:
            return self._encoding_adapter.encode_messages(
                messages=messages,
                request=request,
                tools=tools,
            )
        return None

    def _tool_call_parsing_active(self, request: ChatCompletionRequest) -> bool:
        """Whether this request's output runs through the tool-call parser.

        The reasoning parser is told the same thing, so channel-framed formats
        keep their framing intact exactly when a tool-call parser consumes it.
        """
        if not self.tool_call_parser:
            return False
        if not self._effective_tools(request):
            # With no tools declared, tool_choice only holds its default and limits nothing.
            detector = FunctionCallParser.ToolCallParserEnum[self.tool_call_parser]
            return detector.parses_without_tools()
        return request.tool_choice != "none"

    def _validate_request(self, request: ChatCompletionRequest) -> str | None:
        """Validate that the input is valid."""
        if not request.messages:
            return "Messages cannot be empty."

        if request.chat_template_kwargs and "chat_template" in request.chat_template_kwargs:
            if not self.tokenizer_manager.server_args.trust_request_chat_template:
                return (
                    "Request-supplied chat_template is not allowed. Start the server "
                    "with --trust-request-chat-template to permit it."
                )

        # Global context: token IDs outside the vocabulary are rejected, as on /generate.
        if request.input_ids is not None:
            vocab_size = self.tokenizer_manager.server_args.model_config.vocab_size
            if any(not 0 <= t < vocab_size for t in request.input_ids):
                return "input_ids must contain token IDs within the model vocabulary."

        media_error = self._validate_media_content(request)
        if media_error:
            return media_error

        effective_tools = self._effective_tools(request)
        if (
            isinstance(request.tool_choice, str)
            and request.tool_choice.lower() == "required"
            and not effective_tools
        ):
            return "Tools cannot be empty if tool choice is set to required."

        if request.tool_choice is not None and not isinstance(request.tool_choice, str):
            if not effective_tools:
                return "Tools cannot be empty if tool choice is set to a specific tool."
            tool_name = request.tool_choice.function.name
            tool_exists = any(tool.function.name == tool_name for tool in effective_tools)
            if not tool_exists:
                return f"Tool '{tool_name}' not found in tools list."

        # Removed features: SGLang enforces these choices with constrained decoding.
        if request.tool_choice == "required" or isinstance(request.tool_choice, ToolChoice):
            return (
                "tool_choice 'required' and named tools need constrained decoding, "
                "which is not supported; use 'auto' or 'none'."
            )
        if request.tool_choice != "none" and any(tool.function.strict for tool in effective_tools):
            return (
                "Strict tools need constrained decoding, which is not supported; "
                "leave function.strict unset."
            )
        unsupported_error = self._validate_unsupported_options(request) or self._top_logprobs_error(
            "top_logprobs", request.top_logprobs
        )
        if unsupported_error:
            return unsupported_error

        # Validate tool definitions
        for i, tool in enumerate(effective_tools):
            if tool.function.parameters is None:
                continue
            try:
                # Rewrite DB/ORM-style aliases (e.g. "varchar", "enum", "int")
                # to standard JSON Schema types before validation. RecursionError
                # guards against hand-crafted cyclic schemas so the request gets
                # a 400 instead of crashing into a 500.
                normalize_json_schema_types(tool.function.parameters)
                hoist_json_schema_defs(tool.function.parameters)
                Draft202012Validator.check_schema(
                    without_schema_identifiers(tool.function.parameters)
                )
            except SchemaError as e:
                return f"Tool {i} function has invalid 'parameters' schema: {str(e)}"
            except RecursionError:
                return (
                    f"Tool {i} function 'parameters' schema is too deeply nested "
                    "or contains a cycle."
                )

        max_output_tokens = request.effective_max_tokens
        # Global context: the model's context length is ServerArgs.max_seq_len.
        server_context_length = self.tokenizer_manager.server_args.max_seq_len
        if (
            max_output_tokens
            and server_context_length
            and max_output_tokens > server_context_length
        ) and not self.tokenizer_manager.server_args.allow_auto_truncate:
            return (
                f"max_completion_tokens is too large: {max_output_tokens}."
                f"This model supports at most {server_context_length} completion tokens."
            )

        return None

    def _validate_media_content(self, request: ChatCompletionRequest) -> str | None:
        # Removed features: multimodal models, so every media part is rejected.
        media_type = next(
            (
                part.type
                for message in request.messages
                if isinstance(message.content, list)
                for part in message.content
                if part.type in _MEDIA_CONTENT_PART_TYPES
            ),
            None,
        )
        if media_type is None:
            return None

        return f"Model only supports text input; received unsupported content type '{media_type}'."

    def _validate_unsupported_options(self, request: ChatCompletionRequest) -> str | None:
        """Reject options that SGLang applies but loopsgl cannot honour."""
        response_format = request.response_format
        options = (
            ("n > 1", request.n != 1),
            ("presence_penalty", request.presence_penalty != 0.0),
            ("frequency_penalty", request.frequency_penalty != 0.0),
            ("response_format", response_format is not None and response_format.type != "text"),
        )
        return self._unsupported_options_error(request, options, _UNSUPPORTED_CHAT_FIELDS)

    def _prepare_reasoning_effort(self, request: ChatCompletionRequest) -> None:
        reasoning_effort = None
        # Removed features: the Qwen4, mistral-common and Hunyuan effort handling and named
        # chat templates.
        template_kwargs = request.chat_template_kwargs or {}
        reasoning_effort = template_kwargs.get("reasoning_effort")
        # Keep an explicit effort for template rendering and output parsing.
        if reasoning_effort is None or self.chat_encoding_spec is not None:
            template_kwargs.pop("reasoning_effort", None)

        if reasoning_effort is not None:
            request.reasoning_effort = reasoning_effort

    def _convert_to_internal_request(
        self,
        request: ChatCompletionRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, ChatCompletionRequest]:
        """Convert OpenAI chat completion request to internal format"""
        self._prepare_reasoning_effort(request)

        processed_messages = self._process_messages(request)

        # Build sampling parameters
        sampling_params = request.to_sampling_params(
            stop=processed_messages.stop,
            model_generation_config=self.default_sampling_params,
        )

        # Global context: loopsgl's sampling parameters and request IDs. The parameters are
        # checked before the request ID allocates response state.
        sampling_params = SamplingParams(**sampling_params)
        adapted_request = GenerateReqInput(
            uid=self.tokenizer_manager.new_request(),
            input_ids=processed_messages.prompt_ids,
            sampling_params=sampling_params,
            return_logprob=request.logprobs,
            top_logprobs_num=(request.top_logprobs or 0) if request.logprobs else 0,
            require_reasoning=self._get_reasoning_from_request(request),
        )
        return adapted_request, request

    def _process_messages(self, request: ChatCompletionRequest) -> MessageProcessingResult:
        """Process chat messages and apply chat template"""
        self._apply_request_defaults(request)

        self._patch_reasoning_skip_special_tokens(request)

        effective_tools = self._effective_tools(request)

        tools = None
        if effective_tools and request.tool_choice != "none":
            request.skip_special_tokens = False
            # Removed features: a named tool_choice, which _validate_request rejects.
            if request.tools:
                tools = [item.model_dump() for item in request.tools]

        # When input_ids are provided, skip template tokenization entirely;
        # only stop tokens and tool_call_constraint are needed.
        if request.input_ids is not None:
            result = MessageProcessingResult(
                prompt="",
                prompt_ids=request.input_ids,
                stop=request.stop or [],
            )
        else:
            result = self._apply_jinja_template(request, tools)

        return result

    def _apply_request_defaults(self, request: ChatCompletionRequest) -> None:
        """Settle the thinking and effort that rendering reads; repeating it
        changes nothing."""
        # Removed features: model-specific request normalization.
        if self.default_chat_template_kwargs:
            ctk = dict(request.chat_template_kwargs or {})
            for k, v in self.default_chat_template_kwargs.items():
                ctk.setdefault(k, v)
            request.chat_template_kwargs = ctk
        # Responses reaches here with its kwargs effort unpromoted; the template
        # renders it, so the checkpoint fallback below must not replace it.
        effort = (request.chat_template_kwargs or {}).get("reasoning_effort")
        if effort is not None and request.reasoning_effort is None:
            request.reasoning_effort = effort

    def _apply_jinja_template(
        self,
        request: ChatCompletionRequest,
        tools: list[dict] | None,
    ) -> MessageProcessingResult:
        """Apply Jinja chat template"""
        messages = [msg.model_dump() for msg in request.messages]
        for message in messages:
            normalize_assistant_tool_call_arguments(message, strict=True)

        prompt_ids = self._encode_messages(copy.deepcopy(messages), request, tools=tools)
        if prompt_ids is not None:
            return MessageProcessingResult(prompt="", prompt_ids=prompt_ids, stop=request.stop)

        # As in SGLang, the server template's content format applies, also when the request
        # supplies its own chat_template.
        template_content_format = self.jinja_template_content_format
        openai_compatible_messages = []
        for msg_dict in copy.deepcopy(messages):
            if msg_dict.get("content") is None:
                msg_dict["content"] = ""

            # Process content based on detected template format
            processed_msg = process_content_for_template_format(
                msg_dict,
                template_content_format,
            )

            processed_msg["content"] = normalize_tool_content(
                processed_msg["role"], processed_msg.get("content")
            )

            openai_compatible_messages.append(processed_msg)

        # Handle continue_final_message: separate final assistant message
        openai_compatible_messages = self._handle_last_assistant_message(
            openai_compatible_messages, request
        )

        extra_template_kwargs = {}
        if request.reasoning_effort is not None:
            extra_template_kwargs["reasoning_effort"] = request.reasoning_effort
        if request.chat_template_kwargs:
            extra_template_kwargs.update(request.chat_template_kwargs)

        # Split apply_chat_template(tokenize=True) into render + encode so we
        # can skip add_special_tokens=False on tokenizers that don't auto-add
        # specials (Kimi-like, OpenAI-chat analogue of #25265). Chat
        # templates already include role/special tokens, so the encode must
        # avoid double BOS on tokenizers that would add it.
        encode_kwargs = {"add_special_tokens": False} if self._tokenizer_auto_adds_specials else {}
        try:
            prompt_ids = self._render_and_encode_chat_template(
                openai_compatible_messages,
                tools=tools,
                template_kwargs=extra_template_kwargs,
                encode_kwargs=encode_kwargs,
            )
        except Exception:
            # If the first attempt fails, try with flat function-only format.
            # Some templates (e.g. Mistral) expect tools without the OpenAI wrapper.
            tools = [t["function"] if "function" in t else t for t in tools] if tools else None
            try:
                prompt_ids = self._render_and_encode_chat_template(
                    openai_compatible_messages,
                    tools=tools,
                    template_kwargs=extra_template_kwargs,
                    encode_kwargs=encode_kwargs,
                )
            except _CHAT_TEMPLATE_CLIENT_ERRORS as template_error:
                # Template errors (e.g., from raise_exception in Jinja templates)
                # and TypeError (e.g., tojson filter on Jinja2 Undefined variables)
                # should be treated as client errors (400 BadRequest)
                raise ValueError(str(template_error)) from template_error

        stop = request.stop
        return MessageProcessingResult(prompt="", prompt_ids=prompt_ids, stop=stop)

    def _handle_last_assistant_message(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
    ) -> list[dict[str, Any]]:
        """
        Convert a final text reply to a user message only when it has no
        reasoning_content for the template to render.

        Only processes text-based content (strings), ignoring multimodal content (lists).

        Removed features: continue_final_message, which _validate_request rejects, with the
        assistant prefix it returns.
        """
        if messages and messages[-1].get("role") == "assistant":
            last_content = messages[-1].get("content")
            # Only process string content, ignore multimodal content (lists)
            if isinstance(last_content, str):
                if messages[-1].get("reasoning_content") is None:
                    # Convert the last assistant message to user message
                    messages[-1] = {"role": "user", "content": last_content}
        return messages

    def _render_and_encode_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict]],
        template_kwargs: dict[str, Any],
        encode_kwargs: dict[str, Any],
        add_generation_prompt: bool = True,
    ) -> list[int]:
        rendered_prompt = self.tokenizer_manager.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            return_dict=False,
            **template_kwargs,
        )
        return self.tokenizer_manager.tokenizer.encode(rendered_prompt, **encode_kwargs)

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> StreamingResponse | ErrorResponse | JSONResponse:
        """Handle streaming chat completion request"""
        generator = self._generate_chat_stream(adapted_request, request, raw_request)

        # Kick-start the generator to trigger validation before HTTP 200 is sent.
        # If validation fails (e.g., context length exceeded), we can still return
        # a proper HTTP 400 error response instead of streaming it as SSE payload.
        try:
            first_chunk = await generator.__anext__()
        except ValueError as e:
            return self.create_error_response(str(e))

        async def prepend_first_chunk():
            try:
                yield first_chunk
                async for chunk in generator:
                    yield chunk
            finally:
                await generator.aclose()

        return _ClosingStreamingResponse(
            prepend_first_chunk(),
            media_type="text/event-stream",
            background=self.tokenizer_manager.create_abort_task(adapted_request),
        )

    async def _generate_chat_stream(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> AsyncGenerator[str, None]:
        """Generate streaming chat completion response"""
        created = int(time.time())

        # Parsers for tool calls and reasoning
        parser_dict = {}
        reasoning_parser_dict = {}

        # State tracking for streaming
        is_firsts = {}
        stream_offsets = {}
        has_tool_calls = {}
        finish_reasons = {}

        # Usage tracking
        prompt_tokens = {}
        reasoning_tokens = {}
        completion_tokens = {}
        cached_tokens = {}

        stream_started = False

        def end_frames():
            for idx, finish_reason_data in dict(finish_reasons).items():
                finish_reason_type = finish_reason_data["type"]

                # Change finish_reason to "tool_calls" if we had tool calls and stopped naturally
                final_finish_reason = finish_reason_type
                if (
                    has_tool_calls.get(idx, False)
                    and finish_reason_type == "stop"
                    and not _incomplete_tool_call_indices(parser_dict.get(idx))
                ):
                    final_finish_reason = "tool_calls"

                matched_stop = finish_reason_data.get("matched")
                yield build_sse_content(
                    chunk_id=content["meta_info"]["id"],
                    created=created,
                    model=request.model,
                    index=idx,
                    finish_reason=final_finish_reason,
                    matched_stop=matched_stop,
                )

        stream = self._generate_request(adapted_request, raw_request)
        try:
            include_usage, continuous_usage_stats = should_include_usage(
                request.stream_options,
                self.tokenizer_manager.server_args.stream_response_default_include_usage,
            )

            tool_call_parsing_active = self._tool_call_parsing_active(request)

            async for content in stream:
                index = content.get("index", 0)

                prompt_tokens[index] = content["meta_info"].get("prompt_tokens", 0)
                reasoning_tokens[index] = content["meta_info"].get("reasoning_tokens", 0)
                completion_tokens[index] = content["meta_info"].get("completion_tokens", 0)
                cached_tokens[index] = content["meta_info"].get("cached_tokens", 0)

                finish_reason = content["meta_info"].get("finish_reason", None)
                finish_reason_type = finish_reason["type"] if finish_reason else None

                # Track finish_reason for each index
                if finish_reason_type:
                    finish_reasons[index] = finish_reason

                # First chunk with role
                if is_firsts.get(index, True):
                    is_firsts[index] = False
                    yield build_sse_content(
                        chunk_id=content["meta_info"]["id"],
                        created=created,
                        model=request.model,
                        index=index,
                        role="assistant",
                        content="",
                    )
                    stream_started = True

                choice_logprobs = None
                if request.logprobs and content["meta_info"]["output_token_logprobs"]:
                    choice_logprobs = self._process_response_logprobs(content).model_dump()

                # Generate streaming content (override in subclass for custom behavior)
                async for chunk in self._generate_stream_content(
                    content=content,
                    index=index,
                    request=request,
                    created=created,
                    stream_offsets=stream_offsets,
                    reasoning_parser_dict=reasoning_parser_dict,
                    parser_dict=parser_dict,
                    has_tool_calls=has_tool_calls,
                    finish_reason_type=finish_reason_type,
                    choice_logprobs=choice_logprobs,
                    continuous_usage_stats=continuous_usage_stats,
                    prompt_tokens=prompt_tokens,
                    reasoning_tokens=reasoning_tokens,
                    completion_tokens=completion_tokens,
                    finish_reason=finish_reason,
                    tool_call_parsing_active=tool_call_parsing_active,
                ):
                    yield chunk

            # Send finish_reason chunks for each index that completed
            for chunk in end_frames():
                yield chunk

            # Additional usage chunk
            if include_usage:
                usage = UsageProcessor.calculate_streaming_usage(
                    prompt_tokens,
                    reasoning_tokens,
                    completion_tokens,
                    cached_tokens=cached_tokens,
                    n_choices=request.n,
                    enable_cache_report=self.tokenizer_manager.server_args.enable_cache_report,
                )
                usage_chunk = ChatCompletionStreamResponse(
                    id=content["meta_info"]["id"],
                    created=created,
                    choices=[],  # Empty choices array as per OpenAI spec
                    model=request.model,
                    usage=usage,
                )
                yield f"data: {usage_chunk.model_dump_json()}\n\n"

        except Exception as e:
            if not stream_started or not isinstance(e, ValueError):
                raise
            if isinstance(e, ToolCallParseError):
                logger.warning("Request %s: %s", adapted_request.uid, e)
                error = self.create_streaming_error_response(str(e), e.error_type, 500)
                yield f"data: {error}\n\n"
            else:
                error = self.create_streaming_error_response(str(e))
                yield f"data: {error}\n\n"
        finally:
            # Closing _generate_request runs its cleanup, which aborts the
            # request if it has not finished.
            await stream.aclose()

        yield "data: [DONE]\n\n"

    def _continuous_usage_cached_details(
        self, content: dict[str, Any]
    ) -> PromptTokensDetails | None:
        if not self.tokenizer_manager.server_args.enable_cache_report:
            return None
        return PromptTokensDetails(cached_tokens=content["meta_info"].get("cached_tokens", 0))

    async def _generate_stream_content(
        self,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        stream_offsets: dict[int, int],
        reasoning_parser_dict: dict,
        parser_dict: dict,
        has_tool_calls: dict[int, bool],
        finish_reason_type: str | None,
        choice_logprobs: dict[str, Any] | None,
        continuous_usage_stats: bool,
        prompt_tokens: dict[int, int],
        reasoning_tokens: dict[int, int],
        completion_tokens: dict[int, int],
        *,
        finish_reason: dict[str, Any] | None = None,
        stop_token_ids: list[int] | None = None,
        tool_call_parsing_active: bool | None = None,
    ) -> AsyncGenerator[str, None]:
        """Generate SSE chunks for streaming content."""
        encoding_output = self._encoding_output()
        if encoding_output is not None:
            usage = None
            if continuous_usage_stats:
                usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=prompt_tokens.get(index, 0),
                    reasoning_tokens=reasoning_tokens.get(index, 0),
                    completion_tokens=completion_tokens.get(index, 0),
                    cached_tokens=self._continuous_usage_cached_details(content),
                ).model_dump()
            for chunk in encoding_output.stream_chat_chunks(
                content=content,
                index=index,
                request=request,
                created=created,
                parser_dict=parser_dict,
                has_tool_calls=has_tool_calls,
                finish_reason_type=finish_reason_type,
                choice_logprobs=choice_logprobs,
                usage=usage,
            ):
                yield chunk
            return

        # Global context: replies carry incremental text.
        delta = content["text"]

        finishing = finish_reason_type is not None and finish_reason_type != "abort"
        # Handle reasoning content
        if self.reasoning_parser and request.separate_reasoning:
            reasoning_text, delta = self._process_reasoning_stream(
                index,
                delta,
                reasoning_parser_dict,
                content,
                request,
                finish_reason_type,
            )
            if reasoning_text:
                usage = None
                if continuous_usage_stats:
                    usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens.get(index, 0),
                        reasoning_tokens=reasoning_tokens.get(index, 0),
                        completion_tokens=completion_tokens.get(index, 0),
                        cached_tokens=self._continuous_usage_cached_details(content),
                    ).model_dump()

                yield build_sse_content(
                    chunk_id=content["meta_info"]["id"],
                    created=created,
                    model=request.model,
                    index=index,
                    reasoning_content=reasoning_text,
                    logprobs=choice_logprobs,
                    usage=usage,
                )
                # The first chunk of a reply carries its logprobs.
                choice_logprobs = None

        # Handle tool calls
        if tool_call_parsing_active is None:
            tool_call_parsing_active = self._tool_call_parsing_active(request)
        if tool_call_parsing_active:
            async for chunk in self._process_tool_call_stream(
                index,
                delta,
                parser_dict,
                content,
                request,
                has_tool_calls,
                created=created,
                continuous_usage_stats=continuous_usage_stats,
                flush=finishing,
                finish_reason=finish_reason,
                stop_token_ids=stop_token_ids,
            ):
                if chunk:
                    yield chunk

            # Send any remaining tool call arguments when generation finishes
            if finish_reason_type is not None and index in parser_dict:
                parser = parser_dict[index]
                remaining_chunk = self._check_for_unstreamed_tool_args(
                    parser, content, request, index, created=created
                )
                if remaining_chunk:
                    yield remaining_chunk

        else:
            # Regular content
            if delta:
                usage = None
                if continuous_usage_stats:
                    usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens.get(index, 0),
                        reasoning_tokens=reasoning_tokens.get(index, 0),
                        completion_tokens=completion_tokens.get(index, 0),
                        cached_tokens=self._continuous_usage_cached_details(content),
                    ).model_dump()

                yield build_sse_content(
                    chunk_id=content["meta_info"]["id"],
                    created=created,
                    model=request.model,
                    index=index,
                    content=delta,
                    logprobs=choice_logprobs,
                    usage=usage,
                )
                choice_logprobs = None

        # Global context: a reply holds one token, which may complete no text, so its logprobs
        # get a chunk of their own, also without a parser.
        if choice_logprobs is not None:
            usage = None
            if continuous_usage_stats:
                usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=prompt_tokens.get(index, 0),
                    reasoning_tokens=reasoning_tokens.get(index, 0),
                    completion_tokens=completion_tokens.get(index, 0),
                    cached_tokens=self._continuous_usage_cached_details(content),
                ).model_dump()

            yield build_sse_content(
                chunk_id=content["meta_info"]["id"],
                created=created,
                model=request.model,
                index=index,
                logprobs=choice_logprobs,
                usage=usage,
            )

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> ChatCompletionResponse | ErrorResponse | JSONResponse:
        """Handle non-streaming chat completion request"""
        response = await self._chat_completion_response(adapted_request, request, raw_request)
        return response

    async def _chat_completion_response(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> ChatCompletionResponse | ErrorResponse | JSONResponse:
        # Global context: collect the incremental replies into SGLang's final output dict.
        try:
            ret = None
            async for content in self._generate_request(adapted_request, raw_request):
                ret = self._join_reply(ret, content)
        except ValueError as e:
            return self.create_error_response(str(e))
        if ret is None or ret["meta_info"]["finish_reason"] is None:
            raise RuntimeError("Generation ended without a completed response.")

        if not isinstance(ret, list):
            ret = [ret]

        response = self._build_chat_response(
            request,
            ret,
            int(time.time()),
        )

        return response

    def _build_chat_response(
        self,
        request: ChatCompletionRequest,
        ret: list[dict[str, Any]],
        created: int,
    ) -> ChatCompletionResponse | JSONResponse:
        """Build chat completion response from generation results"""
        choices = []

        encoding_output = self._encoding_output()
        for idx, ret_item in enumerate(ret):
            finish_reason = ret_item["meta_info"]["finish_reason"]

            text = ret_item["text"]

            # Handle reasoning content
            reasoning_text = None
            tool_calls = None
            if encoding_output is not None:
                reasoning_text, text, tool_calls, finish_reason = (
                    encoding_output.parse_chat_response(
                        request=request,
                        output_ids=ret_item["output_ids"],
                        finish_reason=finish_reason,
                    )
                )
            elif self.reasoning_parser and request.separate_reasoning:
                force_reasoning = self._get_reasoning_from_request(request)
                try:
                    parser = ReasoningParser(
                        model_type=self.reasoning_parser,
                        stream_reasoning=False,
                        force_reasoning=force_reasoning,
                        request=request,
                        tokenizer=self.tokenizer_manager.tokenizer,
                        tool_call_parser_active=self._tool_call_parsing_active(request),
                    )
                    reasoning_text, text = parser.parse_non_stream(text)
                except Exception as e:
                    logger.error(f"Reasoning parsing error: {e}")
                    return self.create_error_response(
                        "Failed to parse reasoning content",
                        err_type="InternalServerError",
                        status_code=500,
                    )

            # Handle tool calls
            effective_tools = self._effective_tools(request)
            if encoding_output is None and self._tool_call_parsing_active(request):
                history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)
                try:
                    tool_calls, text, finish_reason = self._process_tool_calls(
                        text,
                        effective_tools,
                        finish_reason,
                        request.tool_choice,
                        history_tool_calls_cnt,
                    )
                except ToolCallParseError as e:
                    logger.warning("Request %s: %s", ret_item["meta_info"]["id"], e)
                    return self.create_error_response(
                        str(e), err_type=e.error_type, status_code=500
                    )

            # NOTE: content should not be None but empty string to make sure retokenize consistency.
            reasoning_text, tool_calls = self._get_parsed_response_fields(
                reasoning_text, tool_calls
            )

            choice_data = ChatCompletionResponseChoice(
                index=idx,
                message=ChatMessage(
                    role="assistant",
                    content=text if text else "",
                    tool_calls=tool_calls,
                    reasoning_content=reasoning_text if reasoning_text else None,
                ),
                logprobs=(
                    self._process_response_logprobs(ret_item).model_dump()
                    if request.logprobs
                    else None
                ),
                finish_reason=finish_reason["type"] if finish_reason else None,
                matched_stop=(
                    finish_reason["matched"]
                    if finish_reason and "matched" in finish_reason
                    else None
                ),
            )
            choices.append(choice_data)

        # Calculate usage.
        usage = UsageProcessor.calculate_response_usage(
            ret,
            n_choices=request.n,
            enable_cache_report=self.tokenizer_manager.server_args.enable_cache_report,
        )

        return ChatCompletionResponse(
            id=ret[0]["meta_info"]["id"],
            created=created,
            model=request.model,
            choices=choices,
            usage=usage,
        )

    def _process_response_logprobs(self, ret_item: dict[str, Any]) -> ChoiceLogprobs:
        """Process the logprobs of a response, or of a streamed reply"""
        output_token_logprobs = ret_item["meta_info"]["output_token_logprobs"]
        output_top_logprobs = ret_item["meta_info"].get("output_top_logprobs", None)
        token_logprobs = self._build_token_logprobs_from_raw(
            output_token_logprobs, output_top_logprobs
        )
        return ChoiceLogprobs(content=token_logprobs)

    def _build_token_logprobs_from_raw(
        self,
        output_token_logprobs: list[Any],
        output_top_logprobs: list[Any] | None,
    ) -> list[ChatCompletionTokenLogprob]:
        """Build OpenAI ChatCompletionTokenLogprob from the engine's raw
        ``(logprob, token_id, token_text)`` triples.

        The engine always keeps the real token id in the triple; the token text
        is a *detokenized display* string that loses fragmentary byte-level
        tokens (e.g. the four single-byte BPE pieces of U+20BB7 decode to
        U+FFFD).  Recovering the OpenAI ``bytes`` field from the display text
        therefore corrupts fragments; we recover the true bytes from the token
        id through the GPT-2 byte decoder instead.

        Only byte-level BPE tokenizers (GPT-2 family) use the byte decoder;
        SentencePiece tokenizers (Mistral, Gemma) fall back to the display
        text, so multi-byte characters like é are NOT corrupted to [233].
        """
        tokenizer = self.tokenizer_manager.tokenizer
        is_byte_level = is_byte_level_tokenizer(tokenizer)
        token_logprobs: list[ChatCompletionTokenLogprob] = []

        for token_idx, item in enumerate(output_token_logprobs):
            # item = (logprob, token_id, token_text)
            logprob, token_id, token_text = item
            if is_byte_level:
                token_bytes = token_id_to_bytes(tokenizer, token_id)
            else:
                token_bytes = None
            if token_bytes is None:
                token_bytes = list((token_text or "").encode("utf-8"))

            top_logprobs: list[TopLogprob] = []
            if output_top_logprobs:
                # Both callers pass rows aligned with output_token_logprobs.
                if token_idx < len(output_top_logprobs):
                    top_row = output_top_logprobs[token_idx]
                    if top_row is not None:
                        for top_logprob, top_id, top_text in top_row:
                            if is_byte_level:
                                top_bytes = token_id_to_bytes(tokenizer, top_id)
                            else:
                                top_bytes = None
                            if top_bytes is None:
                                top_bytes = list((top_text or "").encode("utf-8"))
                            top_logprobs.append(
                                TopLogprob(
                                    token=top_text or "",
                                    bytes=top_bytes,
                                    logprob=top_logprob,
                                )
                            )

            token_logprobs.append(
                ChatCompletionTokenLogprob(
                    token=token_text or "",
                    bytes=token_bytes,
                    logprob=logprob,
                    top_logprobs=top_logprobs,
                )
            )

        return token_logprobs

    def _get_parsed_response_fields(
        self,
        reasoning_text: str | None,
        tool_calls: list[dict] | None,
    ) -> tuple[str | None, list[dict] | None]:
        """Post-process reasoning and tool_calls before building response."""
        return reasoning_text, tool_calls

    def _process_tool_call_id(
        self,
        call_item: ToolCallItem,
        history_tool_calls_cnt: int,
    ) -> str:
        """Process for generating a new and unique `tool_call_id`"""
        # Removed features: the Kimi-K2 tool_call_id format.
        tool_call_id = f"call_{uuid.uuid4().hex[:24]}"
        return tool_call_id

    def _process_tool_calls(
        self,
        text: str,
        tools: list[Any],
        finish_reason: dict[str, Any],
        tool_choice: str | ToolChoice | None = None,
        history_tool_calls_cnt: int = 0,
        stop_token_ids: Sequence[int] | None = None,
    ) -> ToolCallProcessingResult:
        """Process tool calls in the response"""

        # Try model-specific parser when output is in native format.
        # Removed features: required and named tool_choice, which _validate_request rejects.
        if self.tool_call_parser:
            parser = FunctionCallParser(
                tools,
                self.tool_call_parser,
                tokenizer=self.tokenizer_manager.tokenizer,
            )
            if parser.has_tool_call(text):
                try:
                    text, call_info_list = parser.parse_non_stream(text)
                    parser.raise_for_unparsed_call(finish_reason, stop_token_ids=stop_token_ids)
                    if not call_info_list:
                        logger.warning(
                            "Tool call marker present but no complete call parsed "
                            "from %s output; dropping the incomplete call",
                            self.tool_call_parser,
                        )
                        logger.debug(
                            "Unparsed tool call output (%d chars): %r",
                            len(text),
                            text[:2000],
                        )
                        return ToolCallProcessingResult(None, text, finish_reason)

                    tool_calls = []
                    for index, call_info in enumerate(call_info_list):
                        tool_id = self._process_tool_call_id(call_info, history_tool_calls_cnt)
                        # Call ordinal, as in the streaming deltas;
                        # tool_index is the tool's position in the request.
                        tool_calls.append(
                            ToolCall(
                                id=tool_id,
                                index=index,
                                function=FunctionResponse(
                                    name=call_info.name,
                                    arguments=call_info.parameters,
                                ),
                            )
                        )
                    if finish_reason["type"] == "stop":
                        finish_reason["type"] = "tool_calls"
                        finish_reason["matched"] = None
                    return ToolCallProcessingResult(tool_calls, text, finish_reason)
                except ToolCallParseError:
                    raise
                except Exception as e:
                    logger.error(f"Tool call parsing error: {e}")
                    return ToolCallProcessingResult(None, text, finish_reason)

        return ToolCallProcessingResult(None, text, finish_reason)

    def _process_reasoning_stream(
        self,
        index: int,
        delta: str,
        reasoning_parser_dict: dict[int, ReasoningParser],
        content: dict[str, Any],
        request: ChatCompletionRequest,
        finish_reason_type: str | None = None,
    ) -> tuple[str | None, str]:
        """Process reasoning content in streaming response"""
        if index not in reasoning_parser_dict:
            is_force_reasoning = self._get_reasoning_from_request(request)
            reasoning_parser_dict[index] = ReasoningParser(
                self.reasoning_parser,
                request.stream_reasoning,
                is_force_reasoning,
                request,
                tokenizer=self.tokenizer_manager.tokenizer,
                tool_call_parser_active=self._tool_call_parsing_active(request),
            )
        reasoning_parser = reasoning_parser_dict[index]
        reasoning_text, normal_text = reasoning_parser.parse_stream_chunk(delta)
        if finish_reason_type is not None and finish_reason_type != "abort":
            end_reasoning_text, end_normal_text = reasoning_parser.parse_stream_end()
            if end_reasoning_text:
                reasoning_text = (reasoning_text or "") + end_reasoning_text
            if end_normal_text:
                normal_text = (normal_text or "") + end_normal_text
        return reasoning_text, normal_text

    def _get_history_tool_calls_cnt(self, request: ChatCompletionRequest) -> int:
        """Counts the number of tool calls in the request's message history.

        NOTE: This method is only useful for models that include self-increasing
        history tool call idx in tool calls id, such as kimi-k2

        Args:
            request: The chat completion request object.

        Returns:
            The total number of tool calls in the history, or 0 if not applicable.
        """
        messages = getattr(request, "messages", [])
        idx = 0
        for msg in messages:
            if msg.role == "assistant":
                tool_calls = getattr(msg, "tool_calls", None)
                idx += len(list(tool_calls)) if tool_calls is not None else 0  # noqa
        return idx

    def _patch_reasoning_skip_special_tokens(self, request: ChatCompletionRequest) -> None:
        """Keep parser-specific reasoning markers in the decoded text.

        Some reasoning parsers rely on special-token delimiters that would be
        removed during detokenization when ``skip_special_tokens=True``.
        """
        # Removed features: the other parsers that need their markers.
        if self.reasoning_parser == "inkling":
            request.skip_special_tokens = False

    def _get_reasoning_from_request(self, request: ChatCompletionRequest) -> bool:
        """Determine whether reasoning mode should be enabled for this request.

        NOTE: This is predefined based on model's chat template
        """
        if not self.reasoning_parser:
            return False

        # Removed features: SGLang first reads the reasoning toggle detected from the chat
        # template and falls back to the parser default below when none is detected.
        mode = (
            self._reasoning_detector.reasoning_default
            if self._reasoning_detector is not None
            else None
        )
        if mode is None:
            return False
        if mode == "always":
            return True
        if mode in ("thinking", "enable_thinking", "reasoning"):
            return (
                not request.chat_template_kwargs
                or request.chat_template_kwargs.get(mode) is not False
            )
        if mode in ("explicit_thinking", "explicit_enable_thinking"):
            toggle = mode.replace("explicit_", "")
            return (
                request.chat_template_kwargs is not None
                and request.chat_template_kwargs.get(toggle) is True
            )
        logger.warning(
            "Unknown reasoning_default mode '%s', defaulting to reasoning disabled",
            mode,
        )
        return False

    async def _process_tool_call_stream(
        self,
        index: int,
        delta: str,
        parser_dict: dict[int, FunctionCallParser],
        content: dict[str, Any],
        request: ChatCompletionRequest,
        has_tool_calls: dict[int, bool],
        created: int,
        continuous_usage_stats: bool = False,
        flush: bool = False,
        finish_reason: dict[str, Any] | None = None,
        stop_token_ids: list[int] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Process tool calls in streaming response.

        With flush=True (the terminal delta), the parser also drains text it
        held back waiting for a marker that can no longer arrive.
        """
        effective_tools = self._effective_tools(request)
        if index not in parser_dict:
            # Removed features: required and named tool_choice, which _validate_request rejects.
            parser_dict[index] = FunctionCallParser(
                tools=effective_tools,
                tool_call_parser=self.tool_call_parser,
                tokenizer=self.tokenizer_manager.tokenizer,
            )

        parser = parser_dict[index]

        # Each segment is sent text first, then calls; segments are in generation order.
        segments = parser.parse_stream_segments(
            delta,
            finished=flush,
            finish_reason=finish_reason,
            stop_token_ids=stop_token_ids,
        )

        history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)
        for normal_text, calls in segments:
            # Yield normal text
            if normal_text:
                choice_data = ChatCompletionResponseStreamChoice(
                    index=index,
                    delta=DeltaMessage(content=normal_text),
                    finish_reason=None,
                )
                chunk = ChatCompletionStreamResponse(
                    id=content["meta_info"]["id"],
                    created=created,
                    choices=[choice_data],
                    model=request.model,
                )

                # Add usage stats if continuous_usage_stats is enabled
                if continuous_usage_stats:
                    prompt_tokens = content["meta_info"].get("prompt_tokens", 0)
                    completion_tokens = content["meta_info"].get("completion_tokens", 0)
                    reasoning_tokens = content["meta_info"].get("reasoning_tokens", 0)
                    chunk.usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        reasoning_tokens=reasoning_tokens,
                        cached_tokens=self._continuous_usage_cached_details(content),
                    )

                yield f"data: {chunk.model_dump_json()}\n\n"

            # Yield tool calls
            for call_item in calls:
                # Mark that this choice has tool calls
                has_tool_calls[index] = True

                # Tool call ID should be generated only once per tool call
                if call_item.name:
                    # First chunk: include ID and function name
                    tool_call_id = self._process_tool_call_id(call_item, history_tool_calls_cnt)
                    function_name = call_item.name
                else:
                    # Subsequent chunks: null ID and name for argument deltas
                    tool_call_id = None
                    function_name = None

                tool_call = ToolCall(
                    id=tool_call_id,
                    index=call_item.tool_index,
                    function=FunctionResponse(
                        name=function_name,
                        arguments=call_item.parameters,
                    ),
                )
                choice_data = ChatCompletionResponseStreamChoice(
                    index=index,
                    delta=DeltaMessage(tool_calls=[tool_call]),
                    finish_reason=None,
                )
                chunk = ChatCompletionStreamResponse(
                    id=content["meta_info"]["id"],
                    created=created,
                    choices=[choice_data],
                    model=request.model,
                )

                # Add usage stats if continuous_usage_stats is enabled
                if continuous_usage_stats:
                    prompt_tokens = content["meta_info"].get("prompt_tokens", 0)
                    completion_tokens = content["meta_info"].get("completion_tokens", 0)
                    reasoning_tokens = content["meta_info"].get("reasoning_tokens", 0)
                    chunk.usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        reasoning_tokens=reasoning_tokens,
                        cached_tokens=self._continuous_usage_cached_details(content),
                    )

                yield f"data: {chunk.model_dump_json()}\n\n"

    def _check_for_unstreamed_tool_args(
        self,
        parser: FunctionCallParser,
        content: dict[str, Any],
        request: ChatCompletionRequest,
        index: int,
        created: int,
    ) -> str | None:
        """
        Check for any remaining tool call arguments that need to be streamed
        when generation finishes. This ensures tool calls are properly completed
        even if the model generates the final arguments in the last chunk.
        """
        # Get the detector: either from FunctionCallParser or directly if json detector
        detector = parser.detector if hasattr(parser, "detector") else parser

        # Only check if we have tool calls and the detector has tracked data
        if not hasattr(detector, "prev_tool_call_arr") or not detector.prev_tool_call_arr:
            return None

        if not hasattr(detector, "streamed_args_for_tool") or not detector.streamed_args_for_tool:
            return None

        # Get the last tool call that was being processed
        tool_index = len(detector.prev_tool_call_arr) - 1
        if tool_index < 0 or tool_index >= len(detector.streamed_args_for_tool):
            return None
        if tool_index in _incomplete_tool_call_indices(parser):
            return None

        # Get expected vs actual arguments
        expected_args = detector.prev_tool_call_arr[tool_index].get("arguments", {})
        if isinstance(expected_args, str):
            expected_call = expected_args
        else:
            expected_call = json.dumps(expected_args, ensure_ascii=False)
        actual_call = detector.streamed_args_for_tool[tool_index]

        # Check if there are remaining arguments to send
        remaining_call = (
            expected_call[len(actual_call) :] if expected_call.startswith(actual_call) else ""
        )

        if remaining_call:
            # Create tool call chunk with remaining arguments
            tool_call = ToolCall(
                id=None,  # No ID for argument deltas
                index=tool_index,
                function=FunctionResponse(
                    name=None,  # No name for argument deltas
                    arguments=remaining_call,
                ),
            )

            choice_data = ChatCompletionResponseStreamChoice(
                index=index,
                delta=DeltaMessage(tool_calls=[tool_call]),
                finish_reason=None,  # Don't send finish_reason with this chunk
            )

            chunk = ChatCompletionStreamResponse(
                id=content["meta_info"]["id"],
                created=created,
                choices=[choice_data],
                model=request.model,
            )

            return f"data: {chunk.model_dump_json()}\n\n"

        return None
