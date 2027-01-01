# Adapted from SGLang main (commit 833eee7): python/sglang/srt/entrypoints/openai/serving_base.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: generation outputs are StrOutput replies, which _generate_request sends and
# adapts to the output dicts of SGLang's TokenizerManager.generate_request, with the
# incremental text and token ids of SGLang's incremental streaming output. Replies carry the
# loop steps of their text when the request asks for them. Responses are FastAPI JSONResponse
# objects.
# Removed features: LoRA adapters named in the model parameter, custom metric labels, routing
# keys and data-parallel rank headers, request logging, request timing, DeepSeek-V3.2 encoding
# errors and the conversion off the event loop.

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Iterable, Mapping, Optional, Tuple, Union

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from loopsgl.entrypoints.openai.protocol import ErrorResponse, OpenAIServingRequest
from loopsgl.managers.io_struct import GenerateReqInput
from loopsgl.managers.tokenizer_manager import TokenizerManager, extend_logprobs

logger = logging.getLogger(__name__)

_LOGPROB_FIELDS = (
    "input_token_logprobs",
    "input_top_logprobs",
    "output_token_logprobs",
    "output_top_logprobs",
)


# Base class for specific endpoint handlers
class OpenAIServingBase(ABC):
    """Abstract base class for OpenAI endpoint handlers"""

    def __init__(self, tokenizer_manager: TokenizerManager):
        self.tokenizer_manager = tokenizer_manager

    async def handle_request(
        self, request: OpenAIServingRequest, raw_request: Request
    ) -> Union[Any, StreamingResponse, ErrorResponse]:
        """Handle the specific request type with common pattern"""
        try:
            # Validate request
            error_msg = self._validate_request(request)
            if error_msg:
                return self.create_error_response(error_msg)

            adapted_request, processed_request = self._convert_to_internal_request(
                request, raw_request
            )

            # Note(Xinyuan): raw_request below is only used for detecting the connection of the client
            if hasattr(request, "stream") and request.stream:
                return await self._handle_streaming_request(
                    adapted_request, processed_request, raw_request
                )
            else:
                return await self._handle_non_streaming_request(
                    adapted_request, processed_request, raw_request
                )
        except HTTPException as e:
            return self.create_error_response(
                message=e.detail, err_type=str(e.status_code), status_code=e.status_code
            )
        except ValueError as e:
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except Exception as e:
            logger.exception(f"Error in request: {e}")
            return self.create_error_response(
                message=f"Internal server error: {str(e)}",
                err_type="InternalServerError",
                status_code=500,
            )

    @abstractmethod
    def _request_id_prefix(self) -> str:
        """Generate request ID based on request type"""
        pass

    @abstractmethod
    def _convert_to_internal_request(
        self,
        request: OpenAIServingRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, OpenAIServingRequest]:
        """Convert OpenAI request to internal format"""
        pass

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[StreamingResponse, ErrorResponse, JSONResponse]:
        """Handle streaming request

        Override this method in child classes that support streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[Any, ErrorResponse, JSONResponse]:
        """Handle non-streaming request

        Override this method in child classes that support non-streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support non-streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    def _validate_request(self, _: OpenAIServingRequest) -> Optional[str]:
        """Validate request"""
        pass

    @staticmethod
    def _unsupported_options_error(
        request: OpenAIServingRequest,
        options: Iterable[Tuple[str, bool]],
        neutral_values: Mapping[str, Tuple[Any, ...]],
    ) -> Optional[str]:
        """Name the options that a request sets and that loopsgl cannot honour.

        Removed features: options are named with whether the request sets them, and each
        field in neutral_values is set when its value is not one of the listed values, which
        leave the request unchanged in SGLang.
        """
        unsupported = [name for name, is_set in options if is_set]
        unsupported += [
            name
            for name, accepted in neutral_values.items()
            if getattr(request, name) not in accepted
        ]
        if not unsupported:
            return None
        verb = "is" if len(unsupported) == 1 else "are"
        return f"{', '.join(unsupported)} {verb} not supported."

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> JSONResponse:
        """Create an error response"""
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        return JSONResponse(content=error.model_dump(), status_code=status_code)

    def create_streaming_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
    ) -> str:
        """Create a streaming error response"""
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=None,
            code=status_code,
        )
        return json.dumps({"error": error.model_dump()})

    def _top_logprobs_error(self, field: str, value: Optional[int]) -> Optional[str]:
        if value is None:
            return None
        vocab_size = self.tokenizer_manager.server_args.model_config.vocab_size
        if not 0 <= value <= vocab_size:
            return f"{field} must be in [0, {vocab_size}], got {value}."
        return None

    @staticmethod
    def _join_reply(ret: Optional[dict[str, Any]], content: dict[str, Any]) -> dict[str, Any]:
        """Add an incremental reply to the output dict that the earlier ones built."""
        if ret is None:
            return content
        ret["text"] += content["text"]
        ret["output_ids"] += content["output_ids"]
        previous, ret["meta_info"] = ret["meta_info"], content["meta_info"]
        for name in _LOGPROB_FIELDS:
            if name in previous:
                previous[name] += content["meta_info"][name]
                content["meta_info"][name] = previous[name]
        return ret

    async def _generate_request(
        self, adapted_request: GenerateReqInput, raw_request: Request | None
    ) -> AsyncIterator[dict[str, Any]]:
        """Submit the request and yield its replies as SGLang output dicts.

        Global context: this stands in for SGLang's TokenizerManager.generate_request. Each
        dict holds the text and token ids generated since the previous one, as with SGLang's
        incremental streaming output. A generator closed before the last reply aborts the
        request.
        """
        uid = adapted_request.uid
        await self.tokenizer_manager.send_request(adapted_request)
        state = self.tokenizer_manager.rid_to_state[uid]
        responses = self.tokenizer_manager._wait_one_response(uid, request=raw_request)
        try:
            async for reply in responses:
                meta_info = state.build_meta_info(f"{self._request_id_prefix()}{uid}", reply)
                # Loops: one loop-step count per character of the text, when requested.
                if reply.incremental_loop_steps is not None:
                    meta_info["loop_steps"] = reply.incremental_loop_steps
                if adapted_request.return_logprob:
                    extend_logprobs(
                        meta_info,
                        reply,
                        adapted_request.top_logprobs_num,
                        self.tokenizer_manager.tokenizer,
                    )
                yield {
                    "index": 0,
                    "text": reply.incremental_output,
                    "output_ids": reply.output_ids,
                    "meta_info": meta_info,
                }
        finally:
            # Closing the waiter aborts the request if it has not finished.
            await responses.aclose()
