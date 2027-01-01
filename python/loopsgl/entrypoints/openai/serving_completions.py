# Adapted from SGLang main (commit 833eee7):
# python/sglang/srt/entrypoints/openai/serving_completions.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: sampling parameters are loopsgl's SamplingParams, generation outputs come from
# OpenAIServingBase._generate_request with incremental text, and request IDs are loopsgl's
# integer UIDs. A request with several prompts becomes one internal request per prompt, whose
# replies _generate_requests merges.
# Removed features: n > 1, best_of > 1, presence and frequency
# penalties, logit_bias, response_format, min_p, repetition_penalty, min_tokens, grammar
# constraints, stop token IDs and regexes, hidden states, routed experts, token IDs,
# cached-token and speculative-decoding details, LoRA adapters, sessions, custom logit
# processors, watermarks, multimodal inputs, request IDs, cache salts, priorities, PD and DP
# routing (requests that set any of them are rejected), custom metric
# labels, sglext, error aborts with a status code and weight-version
# metadata.

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import TYPE_CHECKING, Any

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from loopsgl.core import SamplingParams
from loopsgl.entrypoints.openai.protocol import (
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    CompletionResponseStreamChoice,
    CompletionStreamResponse,
    ErrorResponse,
    PDRoutingFields,
)
from loopsgl.entrypoints.openai.serving_base import OpenAIServingBase
from loopsgl.entrypoints.openai.serving_chat import _ClosingStreamingResponse
from loopsgl.entrypoints.openai.usage_processor import UsageProcessor
from loopsgl.entrypoints.openai.utils import should_include_usage, to_openai_style_logprobs
from loopsgl.managers.io_struct import GenerateReqInput
from loopsgl.parser.code_completion_parser import (
    generate_completion_prompt,
    load_completion_template,
)

if TYPE_CHECKING:
    from loopsgl.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

# Removed features: request fields that SGLang applies and loopsgl cannot honour, each with the
# values that leave a request unchanged. A request that sets another value is rejected.
_UNSUPPORTED_COMPLETION_FIELDS: dict[str, tuple[Any, ...]] = {
    "best_of": (None, 1),
    "logit_bias": (None, {}),
    "return_hidden_states": (False,),
    "return_routed_experts": (False,),
    "return_cached_tokens_details": (False,),
    "return_spec_tokens_details": (False,),
    "return_token_ids": (False,),
    "min_p": (0.0,),
    "min_tokens": (0,),
    "json_schema": (None,),
    "regex": (None,),
    "ebnf": (None,),
    "repetition_penalty": (1.0,),
    "stop_token_ids": (None, []),
    "stop_regex": (None, []),
    "lora_path": (None,),
    "session_id": (None,),
    "session_params": (None,),
    "custom_params": (None,),
    "custom_logit_processor": (None,),
    "watermark": (None,),
    "images_config": (None,),
    "mm_processor_kwargs": (None,),
    "rid": (None,),
    "extra_key": (None,),
    "cache_salt": (None,),
    "priority": (None,),
    **dict.fromkeys(PDRoutingFields.model_fields, (None,)),
}


class OpenAIServingCompletion(OpenAIServingBase):
    """Handler for /v1/completion requests"""

    def __init__(
        self,
        tokenizer_manager: TokenizerManager,
    ):
        super().__init__(tokenizer_manager)
        template = tokenizer_manager.server_args.completion_template
        self.completion_template_name = (
            load_completion_template(template) if template is not None else None
        )

    def _request_id_prefix(self) -> str:
        return "cmpl-"

    def _validate_request(self, request: CompletionRequest) -> str | None:
        """Validate that the input is valid."""
        prompts = self._get_prompts(request)
        if any(not p for p in prompts):
            return "Prompt cannot be empty"

        # Global context: token IDs outside the vocabulary are rejected, as on /generate.
        vocab_size = self.tokenizer_manager.server_args.model_config.vocab_size
        if any(isinstance(p, list) and any(not 0 <= t < vocab_size for t in p) for p in prompts):
            return "input_ids must contain token IDs within the model vocabulary."
        # Added: SGLang ignores a suffix without a template.
        if request.suffix:
            if self.completion_template_name is None:
                return "suffix needs a completion template; set --completion-template."
            if any(isinstance(p, list) for p in prompts):
                return "suffix is not supported for prompts of token IDs."

        return self._validate_unsupported_options(request) or self._top_logprobs_error(
            "logprobs", request.logprobs
        )

    @staticmethod
    def _get_prompts(request: CompletionRequest) -> list[str] | list[list[int]]:
        """Return the prompts of the request as a list, also for a single prompt."""
        prompt = request.prompt
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], (str, list)):
            return prompt
        return [prompt]

    def _validate_unsupported_options(self, request: CompletionRequest) -> str | None:
        """Reject options that SGLang applies but loopsgl cannot honour."""
        response_format = request.response_format
        options = (
            ("n > 1", request.n != 1),
            ("presence_penalty", request.presence_penalty != 0.0),
            ("frequency_penalty", request.frequency_penalty != 0.0),
            ("response_format", response_format is not None and response_format.type != "text"),
        )
        return self._unsupported_options_error(request, options, _UNSUPPORTED_COMPLETION_FIELDS)

    def _convert_to_internal_request(
        self,
        request: CompletionRequest,
        raw_request: Request = None,
    ) -> tuple[list[GenerateReqInput], CompletionRequest]:
        """Convert OpenAI completion request to internal format"""
        # Process prompt
        prompts = self._get_prompts(request)
        if request.suffix:
            prompts = [
                generate_completion_prompt(p, request.suffix, self.completion_template_name)
                for p in prompts
            ]

        # Build sampling parameters
        sampling_params = self._build_sampling_params(request)

        # Global context: loopsgl's sampling parameters and request IDs. The parameters are
        # checked before the request ID allocates response state.
        batch_params = [SamplingParams(**sampling_params) for _ in prompts]
        adapted_requests = [
            GenerateReqInput(
                uid=self.tokenizer_manager.new_request(),
                sampling_params=params,
                text=prompt if isinstance(prompt, str) else None,
                input_ids=None if isinstance(prompt, str) else prompt,
                return_logprob=request.logprobs is not None,
                top_logprobs_num=request.logprobs or 0,
                # The scores of an echoed prompt.
                logprob_start_len=0 if request.echo and request.logprobs else -1,
            )
            for prompt, params in zip(prompts, batch_params, strict=True)
        ]

        return adapted_requests, request

    def _build_sampling_params(self, request: CompletionRequest) -> dict[str, Any]:
        """Build sampling parameters for the request"""
        # Start with common parameters
        sampling_params = {
            "temperature": request.temperature,
            "max_new_tokens": request.max_tokens,
            "stop": request.stop,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "no_stop_trim": request.no_stop_trim,
            "ignore_eos": request.ignore_eos,
            "skip_special_tokens": request.skip_special_tokens,
            "sampling_seed": request.seed,
            "num_loops": request.num_loops,
        }

        return sampling_params

    async def _generate_requests(
        self, adapted_requests: list[GenerateReqInput], raw_request: Request | None
    ) -> AsyncIterator[dict[str, Any]]:
        """Submit the requests and yield their replies as they arrive, each with its index.

        This is the merge of SGLang's TokenizerManager._handle_batch_request. An error in one
        request, or closing the generator, aborts the others.
        """
        streams = [self._generate_request(obj, raw_request) for obj in adapted_requests]
        tasks = {
            asyncio.create_task(stream.__anext__()): index for index, stream in enumerate(streams)
        }
        try:
            while tasks:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in sorted(done, key=tasks.__getitem__):
                    index = tasks.pop(task)
                    try:
                        content = task.result()
                    except StopAsyncIteration:
                        continue
                    tasks[asyncio.create_task(streams[index].__anext__())] = index
                    yield {**content, "index": index}
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for obj, stream in zip(adapted_requests, streams, strict=True):
                await stream.aclose()
                # A stream that never started has no cleanup of its own.
                self.tokenizer_manager.rid_to_state.pop(obj.uid, None)

    async def _handle_streaming_request(
        self,
        adapted_request: list[GenerateReqInput],
        request: CompletionRequest,
        raw_request: Request,
    ) -> StreamingResponse | ErrorResponse | JSONResponse:
        """Handle streaming completion request"""
        generator = self._generate_completion_stream(adapted_request, request, raw_request)

        # Kick-start the generator to trigger validation before HTTP 200 is sent.
        try:
            first_chunk = await generator.__anext__()
        except ValueError as e:
            return self.create_error_response(str(e))

        async def prepend_first_chunk():
            # Global context: the generator is closed with the stream, as in the chat handler.
            try:
                yield first_chunk
                async for chunk in generator:
                    yield chunk
            finally:
                await generator.aclose()

        # Global context: the chat handler's response class, which closes the stream however
        # it ends.
        return _ClosingStreamingResponse(
            prepend_first_chunk(),
            media_type="text/event-stream",
            background=self.tokenizer_manager.create_abort_task(adapted_request),
        )

    async def _generate_completion_stream(
        self,
        adapted_request: list[GenerateReqInput],
        request: CompletionRequest,
        raw_request: Request,
    ) -> AsyncGenerator[str, None]:
        """Generate streaming completion response"""
        created = int(time.time())

        # State tracking for streaming
        stream_offsets = {}

        # Usage tracking
        prompt_tokens = {}
        reasoning_tokens = {}
        completion_tokens = {}
        cached_tokens = {}

        stream_started = False
        stream = self._generate_requests(adapted_request, raw_request)
        try:
            include_usage, continuous_usage_stats = should_include_usage(
                request.stream_options,
                self.tokenizer_manager.server_args.stream_response_default_include_usage,
            )

            async for content in stream:
                index = content.get("index", 0)

                text = content["text"]
                prompt_tokens[index] = content["meta_info"].get("prompt_tokens", 0)
                reasoning_tokens[index] = content["meta_info"].get("reasoning_tokens", 0)
                completion_tokens[index] = content["meta_info"].get("completion_tokens", 0)
                cached_tokens[index] = content["meta_info"].get("cached_tokens", 0)

                finish_reason = content["meta_info"].get("finish_reason", None)
                finish_reason_type = finish_reason["type"] if finish_reason else None

                is_first_chunk = index not in stream_offsets
                # Handle echo for first chunk
                if is_first_chunk:  # The first chunk
                    if request.echo:
                        echo_text = self._get_echo_text(request, index)
                        text = echo_text + text

                # Generate delta
                # Global context: replies carry incremental text.
                delta = text
                stream_offsets[index] = len(content["text"])

                choice_data = CompletionResponseStreamChoice(
                    index=index,
                    text=delta,
                    logprobs=self._build_logprobs(request, content),
                    finish_reason=finish_reason_type,
                    matched_stop=(
                        finish_reason["matched"]
                        if finish_reason and "matched" in finish_reason
                        else None
                    ),
                )
                chunk = CompletionStreamResponse(
                    id=content["meta_info"]["id"],
                    created=created,
                    object="text_completion",
                    choices=[choice_data],
                    model=request.model,
                )

                # Add usage stats if continuous_usage_stats is enabled
                if continuous_usage_stats:
                    chunk.usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens.get(index, 0),
                        completion_tokens=completion_tokens.get(index, 0),
                        reasoning_tokens=reasoning_tokens.get(index, 0),
                    )

                yield f"data: {chunk.model_dump_json()}\n\n"
                stream_started = True

            # Handle final usage chunk
            if include_usage:
                usage = UsageProcessor.calculate_streaming_usage(
                    prompt_tokens,
                    reasoning_tokens,
                    completion_tokens,
                    cached_tokens=cached_tokens,
                    n_choices=request.n,
                    enable_cache_report=self.tokenizer_manager.server_args.enable_cache_report,
                )
                final_usage_chunk = CompletionStreamResponse(
                    id=content["meta_info"]["id"],
                    created=created,
                    choices=[],
                    model=request.model,
                    usage=usage,
                )
                final_usage_data = final_usage_chunk.model_dump_json(exclude_none=True)
                yield f"data: {final_usage_data}\n\n"

        except Exception as e:
            if not stream_started:
                raise
            error = self.create_streaming_error_response(str(e))
            yield f"data: {error}\n\n"
        finally:
            # Global context: closing the stream runs its cleanup, which aborts the requests
            # that have not finished.
            await stream.aclose()

        yield "data: [DONE]\n\n"

    async def _handle_non_streaming_request(
        self,
        adapted_request: list[GenerateReqInput],
        request: CompletionRequest,
        raw_request: Request,
    ) -> CompletionResponse | ErrorResponse | JSONResponse:
        """Handle non-streaming completion request"""
        # Global context: collect the incremental replies into SGLang's final output dict.
        try:
            ret: list[dict[str, Any] | None] = [None] * len(adapted_request)
            async for content in self._generate_requests(adapted_request, raw_request):
                index = content["index"]
                ret[index] = self._join_reply(ret[index], content)
        except ValueError as e:
            return self.create_error_response(str(e))
        if any(item is None or item["meta_info"]["finish_reason"] is None for item in ret):
            raise RuntimeError("Generation ended without a completed response.")

        response = self._build_completion_response(
            request,
            ret,
            int(time.time()),
        )

        return response

    def _build_completion_response(
        self,
        request: CompletionRequest,
        ret: list[dict[str, Any]],
        created: int,
    ) -> CompletionResponse:
        """Build completion response from generation results"""
        choices = []
        echo = False

        # Prepare echo prompts if needed
        echo_prompts = []
        if request.echo:
            echo_prompts = self._prepare_echo_prompts(request)
            echo = True

        for idx, ret_item in enumerate(ret):
            text = ret_item["text"]

            # Handle echo
            if echo:
                prompt_index = idx // request.n
                text = echo_prompts[prompt_index] + text

            finish_reason = ret_item["meta_info"]["finish_reason"]

            choice_data = CompletionResponseChoice(
                index=idx,
                text=text,
                logprobs=self._build_logprobs(request, ret_item),
                finish_reason=finish_reason["type"] if finish_reason else None,
                matched_stop=(
                    finish_reason["matched"]
                    if finish_reason and "matched" in finish_reason
                    else None
                ),
            )
            choices.append(choice_data)

        # Calculate usage
        cache_report = self.tokenizer_manager.server_args.enable_cache_report
        usage = UsageProcessor.calculate_response_usage(
            ret, n_choices=request.n, enable_cache_report=cache_report
        )

        return CompletionResponse(
            id=ret[0]["meta_info"]["id"],
            model=request.model,
            created=created,
            choices=choices,
            usage=usage,
        )

    def _build_logprobs(
        self, request: CompletionRequest, content: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Format the scores of a reply; an echoed prompt has its scores in the first one."""
        if request.logprobs is None:
            return None
        meta_info = content["meta_info"]
        # Global context: a reply without new scores has none, as in SGLang's stream.
        if not meta_info["output_token_logprobs"] and not meta_info["input_token_logprobs"]:
            return None
        return to_openai_style_logprobs(
            input_token_logprobs=meta_info["input_token_logprobs"],
            input_top_logprobs=meta_info.get("input_top_logprobs"),
            output_token_logprobs=meta_info["output_token_logprobs"],
            output_top_logprobs=meta_info.get("output_top_logprobs"),
            tokenizer=self.tokenizer_manager.tokenizer,
        ).model_dump()

    def _get_echo_text(self, request: CompletionRequest, index: int) -> str:
        """Get echo text for streaming response"""
        if isinstance(request.prompt, str):
            # for the case of single str prompts
            return request.prompt
        elif isinstance(request.prompt, list):
            if isinstance(request.prompt[0], str):
                # for the case of multiple str prompts
                return request.prompt[index // request.n]
            elif isinstance(request.prompt[0], int):
                # for the case of single token ids prompt
                return self.tokenizer_manager.tokenizer.decode(
                    request.prompt, skip_special_tokens=True
                )
            elif isinstance(request.prompt[0], list) and isinstance(request.prompt[0][0], int):
                # for the case of multiple token ids prompts
                return self.tokenizer_manager.tokenizer.decode(
                    request.prompt[index // request.n],
                    skip_special_tokens=True,
                )
        return ""

    def _prepare_echo_prompts(self, request: CompletionRequest) -> list[str]:
        """Prepare echo prompts for non-streaming response"""
        # TODO: handle the case prompt is token ids
        if isinstance(request.prompt, list) and isinstance(request.prompt[0], str):
            # for the case of multiple str prompts
            return request.prompt
        elif isinstance(request.prompt, list) and isinstance(request.prompt[0], list):
            # for the case of multiple token ids prompts
            return [
                self.tokenizer_manager.tokenizer.decode(prompt, skip_special_tokens=True)
                for prompt in request.prompt
            ]
        elif isinstance(request.prompt, list) and isinstance(request.prompt[0], int):
            # for the case of single token ids prompt
            return [
                self.tokenizer_manager.tokenizer.decode(request.prompt, skip_special_tokens=True)
            ]
        else:
            # for the case of single str prompt
            return [request.prompt]
