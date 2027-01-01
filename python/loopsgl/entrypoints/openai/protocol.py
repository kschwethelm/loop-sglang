# Adapted from SGLang main (commit 833eee7): python/sglang/srt/entrypoints/openai/protocol.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every model except the model list, the completion and chat-completion
# requests, messages, content parts, tools, responses and stream chunks, the content-hash check
# on image URLs, tool_reference content parts, message-level tools, deferred tool loading, the
# phase and prefix message fields, the root and latest_reminder roles, hidden states, token
# IDs, meta info, sglext, flat raw logprobs, the parent and max_model_len model-card fields, the
# multimodal prompt-token details, XGrammar's structural tag format, the DocSplitOptions model,
# the Kimi-K3 include_internal_content stream option, the Qwen4 record of thinking enabled by
# an effort, and the request-to-sampling-parameter mapping of the fields that loopsgl rejects.
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Tuple,
    TypeAlias,
    Union,
    get_args,
)

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    SerializationInfo,
    StrictBool,
    field_validator,
    model_serializer,
    model_validator,
)

OPENAI_MAX_N = 128

DEFAULT_MODEL_NAME = "default"


class ModelCard(BaseModel):
    """Model cards."""

    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "sglang"
    root: Optional[str] = None


class ModelList(BaseModel):
    """Model list consists of model cards."""

    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    object: str = "error"
    message: str
    type: str
    param: Optional[str] = None
    code: int


class PromptTokensDetails(BaseModel):
    """Details about prompt tokens."""

    cached_tokens: int = 0


class CompletionTokensDetails(BaseModel):
    """Details about completion tokens."""

    reasoning_tokens: int = 0


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: Optional[int] = 0
    # Used to return cached tokens info when --enable-cache-report is set
    prompt_tokens_details: Optional[PromptTokensDetails] = None
    reasoning_tokens: Optional[int] = 0
    # The OpenAI location of reasoning_tokens; always set, so 0 means no reasoning.
    completion_tokens_details: Optional[CompletionTokensDetails] = None


class StreamOptions(BaseModel):
    include_usage: Optional[bool] = None
    continuous_usage_stats: Optional[bool] = False


class JsonSchemaResponseFormat(BaseModel):
    name: str
    description: Optional[str] = None
    # use alias to workaround pydantic conflict
    schema_: Optional[Dict[str, object]] = Field(alias="schema", default=None)
    # The OpenAI wire contract accepts JSON booleans only; StrictBool rejects
    # the values lax pydantic would coerce ("yes", "on", 0, 1, ...), matching
    # OpenAI's 422 behavior. Omitted (None) keeps its meaning.
    strict: Optional[StrictBool] = None


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: Optional[JsonSchemaResponseFormat] = None


class StructuresResponseFormat(BaseModel):
    begin: str
    schema_: Optional[Dict[str, object]] = Field(alias="schema", default=None)
    end: str


# NOTE(dark): keep this for backward compatibility
class LegacyStructuralTagResponseFormat(BaseModel):
    type: Literal["structural_tag"]
    structures: List[StructuresResponseFormat]
    triggers: List[str]
    at_least_one: bool = False


# Removed features: XGrammar's structural tag format.
StructuralTagResponseFormat: TypeAlias = LegacyStructuralTagResponseFormat


class PDRoutingFields(BaseModel):
    """PD and DP routing fields a router may inject into a request."""

    # For PD disaggregation
    bootstrap_host: Optional[Union[List[str], str]] = None
    bootstrap_port: Optional[Union[List[Optional[int]], int]] = None
    bootstrap_room: Optional[Union[List[int], int]] = None

    # For DP routing -- external router assigns a specific DP worker
    routed_dp_rank: Optional[int] = None
    # For PD disagg -- hint telling decode which prefill DP worker has the KV cache
    disagg_prefill_dp_rank: Optional[int] = None


class CompletionRequest(PDRoutingFields):
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/completions/create
    model: str = Field(
        default=DEFAULT_MODEL_NAME,
        description="Model name.",
    )
    prompt: Union[List[int], List[List[int]], str, List[str]]
    best_of: Optional[int] = None
    echo: bool = False
    frequency_penalty: float = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[int] = None
    max_tokens: int = 16
    n: int = Field(default=1, ge=1, le=OPENAI_MAX_N)
    presence_penalty: float = 0.0
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    suffix: Optional[str] = None
    temperature: float = 1.0
    top_p: float = 1.0
    user: Optional[str] = None
    return_hidden_states: Union[bool, Literal["last"]] = False
    return_routed_experts: bool = False
    routed_experts_start_len: int = 0
    return_cached_tokens_details: bool = False
    return_spec_tokens_details: bool = False
    return_token_ids: bool = False

    # Extra parameters for SRT backend only and will be ignored by OpenAI models.
    top_k: int = -1
    min_p: float = 0.0
    min_tokens: int = 0
    json_schema: Optional[str] = None
    regex: Optional[str] = None
    ebnf: Optional[str] = None
    repetition_penalty: float = 1.0
    stop_token_ids: Optional[List[int]] = None
    stop_regex: Optional[Union[str, List[str]]] = None
    no_stop_trim: bool = False
    ignore_eos: bool = False
    num_loops: Optional[int] = None
    skip_special_tokens: bool = True
    lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None
    session_id: Optional[str] = None
    session_params: Optional[Dict] = None
    response_format: Optional[Union[ResponseFormat, StructuralTagResponseFormat]] = None
    custom_params: Optional[Dict] = None
    custom_logit_processor: Optional[str] = None
    watermark: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Per-request watermark settings: enabled, key, and context_window. "
            "A key implicitly enables watermarking."
        ),
    )

    images_config: Optional[Dict] = None
    # Per-request processor overrides; MiniCPM-V 4.7 reads them (downsample_mode,
    # max_slice_nums), flattening images_/videos_kwargs into one request-wide profile.
    # Unlimited-OCR v2 reads them as defaults under images_config.
    mm_processor_kwargs: Optional[Dict] = None

    # For request id
    rid: Optional[Union[List[str], str]] = None
    # Extra key for caller-defined request classification
    extra_key: Optional[Union[List[str], str]] = None
    # Cache salt for request caching
    cache_salt: Optional[Union[List[str], str]] = None
    # Priority for the request
    priority: Optional[int] = None

    # For custom metric labels
    custom_labels: Optional[Dict[str, str]] = None

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens_positive(cls, v):
        if v is not None and v <= 0:
            raise ValueError("max_tokens must be positive")
        return v


class LogProbs(BaseModel):
    text_offset: List[int] = Field(default_factory=list)
    token_logprobs: List[Optional[float]] = Field(default_factory=list)
    tokens: List[str] = Field(default_factory=list)
    top_logprobs: List[Optional[Dict[str, float]]] = Field(default_factory=list)


class TopLogprob(BaseModel):
    token: str
    bytes: List[int]
    logprob: float


class ChatCompletionTokenLogprob(BaseModel):
    token: str
    bytes: List[int]
    logprob: float
    top_logprobs: List[TopLogprob]


class ChoiceLogprobs(BaseModel):
    # build for v1/chat/completions response
    content: List[ChatCompletionTokenLogprob]


class CompletionResponseChoice(BaseModel):
    index: int
    text: str
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[Literal["stop", "length", "content_filter", "abort"]] = None
    matched_stop: Union[None, int, str] = None


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseChoice]
    usage: UsageInfo


class CompletionResponseStreamChoice(BaseModel):
    index: int
    text: str
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[Literal["stop", "length", "content_filter", "abort"]] = None
    matched_stop: Union[None, int, str] = None


class CompletionStreamResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None


class ChatCompletionMessageContentTextPart(BaseModel):
    type: Literal["text"]
    text: str


class ChatCompletionMessageContentThinkingPart(BaseModel):
    type: Literal["thinking", "reasoning"]
    thinking: Optional[str] = None
    text: Optional[str] = None

    @model_validator(mode="after")
    def validate_payload(self):
        if (self.thinking is None) == (self.text is None):
            raise ValueError("thinking parts require exactly one of 'thinking' or 'text'")
        return self


class ChatCompletionMessageContentImageURL(BaseModel):
    url: str
    detail: Optional[Literal["auto", "low", "high"]] = "auto"
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    max_long_side_pixel: Optional[int] = None
    content_hash: Optional[str] = None

    @field_validator("detail", mode="before")
    @classmethod
    def _default_detail_is_auto(cls, value: Any) -> Any:
        return "auto" if value == "default" else value


class ChatCompletionMessageContentVideoURL(BaseModel):
    url: str
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    fps: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    max_frames: Optional[int] = Field(default=None, gt=0)
    max_tokens_per_frame: Optional[int] = Field(default=None, gt=0)
    max_image_tokens: Optional[int] = Field(default=None, gt=0)
    max_long_side_pixel: Optional[int] = None


class ChatCompletionMessageContentAudioURL(BaseModel):
    url: str


class ChatCompletionMessageContentImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ChatCompletionMessageContentImageURL
    modalities: Optional[Literal["image", "multi-images", "video"]] = "image"

    @field_validator("image_url", mode="before")
    @classmethod
    def _accept_bare_url(cls, value: Any) -> Any:
        return {"url": value} if isinstance(value, str) else value


class ChatCompletionMessageContentVideoPart(BaseModel):
    type: Literal["video_url"]
    video_url: ChatCompletionMessageContentVideoURL


class ChatCompletionMessageContentInputAudio(BaseModel):
    data: str
    format: Literal["wav", "mp3"]


_AUDIO_FORMAT_TO_MIME_TYPE = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
}


class ChatCompletionMessageContentAudioURLPart(BaseModel):
    type: Literal["audio_url"]
    audio_url: ChatCompletionMessageContentAudioURL


class ChatCompletionMessageContentAudioInlinePart(BaseModel):
    type: Literal["input_audio"]
    input_audio: ChatCompletionMessageContentInputAudio


def _to_audio_url_part(
    part: Union[
        ChatCompletionMessageContentAudioURLPart,
        ChatCompletionMessageContentAudioInlinePart,
    ],
) -> ChatCompletionMessageContentAudioURLPart:
    if isinstance(part, ChatCompletionMessageContentAudioURLPart):
        return part

    audio = part.input_audio
    return ChatCompletionMessageContentAudioURLPart(
        type="audio_url",
        audio_url=ChatCompletionMessageContentAudioURL(
            url=f"data:{_AUDIO_FORMAT_TO_MIME_TYPE[audio.format]};base64,{audio.data}"
        ),
    )


# Audio arrives by reference as `audio_url`, holding a URL or a data URI, or
# inline as OpenAI's `input_audio`, holding base64. Inline audio is converted to
# the equivalent data URI as it validates.
ChatCompletionMessageContentAudioPart = Annotated[
    Union[
        ChatCompletionMessageContentAudioURLPart,
        ChatCompletionMessageContentAudioInlinePart,
    ],
    AfterValidator(_to_audio_url_part),
]


# Removed features: tool_reference parts. Media parts validate so that a text-only
# model can reject them with a clear error (OpenAIServingChat._validate_media_content).
ChatCompletionMessageContentPart = Union[
    ChatCompletionMessageContentTextPart,
    ChatCompletionMessageContentThinkingPart,
    ChatCompletionMessageContentImagePart,
    ChatCompletionMessageContentVideoPart,
    ChatCompletionMessageContentAudioPart,
]


def _is_stream_delta(info: SerializationInfo) -> bool:
    return bool(info.context and info.context.get("stream_delta"))


class FunctionResponse(BaseModel):
    """Function response."""

    name: Optional[str] = None
    arguments: Optional[str | Dict[str, Any]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info: SerializationInfo):
        # Continuation chunks must not carry a name key, not even null; the
        # arguments key must always be present.
        data = handler(self)
        if not _is_stream_delta(info):
            return data
        if data.get("name") is None:
            data.pop("name", None)
        if data.get("arguments") is None:
            data["arguments"] = ""
        return data


class ToolCall(BaseModel):
    """Tool call response."""

    id: Optional[str] = None
    index: Optional[int] = None
    type: Literal["function"] = "function"
    function: FunctionResponse

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info: SerializationInfo):
        # Continuation chunks (id is None) may only carry index +
        # function.arguments; id/type must not appear, not even null.
        data = handler(self)
        if not _is_stream_delta(info):
            return data
        if data.get("id") is None:
            data.pop("id", None)
            data.pop("type", None)
        if data.get("index") is None:
            data.pop("index", None)
        return data


# Removed features: the root and latest_reminder roles, which only SGLang's custom chat
# encodings read.
_GenericMessageRole = Literal["system", "assistant", "tool", "function", "developer"]
_GENERIC_MESSAGE_ROLES: Tuple[str, ...] = get_args(_GenericMessageRole)


class ChatCompletionMessageGenericParam(BaseModel):
    role: _GenericMessageRole
    content: Union[str, List[ChatCompletionMessageContentPart], None] = Field(default=None)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])

    @model_validator(mode="after")
    def validate_assistant_tool_call_names(self):
        # FunctionResponse.name is optional for streaming deltas,
        # but request history must name each call so the chat template can render it.
        if self.role != "assistant" or not self.tool_calls:
            return self
        for index, tool_call in enumerate(self.tool_calls):
            name = tool_call.function.name
            if not isinstance(name, str) or not name:
                raise ValueError(f"tool_calls[{index}]: 'function.name' is required")
        return self

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, v):
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower not in _GENERIC_MESSAGE_ROLES:
                allowed = ", ".join(repr(r) for r in _GENERIC_MESSAGE_ROLES)
                raise ValueError(f"'role' must be one of {allowed} (case-insensitive).")
            return v_lower
        raise ValueError("'role' must be a string")

    @model_validator(mode="before")
    @classmethod
    def _reasoning_alias(cls, data):
        # Prior-turn reasoning may arrive as `reasoning`; reasoning_content wins
        # if both are given.
        if (
            isinstance(data, dict)
            and isinstance(data.get("role"), str)
            and data["role"].lower() == "assistant"
            and isinstance(data.get("reasoning"), str)
            and data.get("reasoning_content") is None
        ):
            data = {**data, "reasoning_content": data["reasoning"]}
        return data

    @model_validator(mode="after")
    def validate_thinking_parts_role(self):
        if self.role != "assistant" and isinstance(self.content, list):
            for part in self.content:
                if isinstance(part, ChatCompletionMessageContentThinkingPart):
                    raise ValueError("thinking content parts are only valid in assistant messages")
        return self


class ChatCompletionMessageUserParam(BaseModel):
    role: Literal["user"]
    content: Union[str, List[ChatCompletionMessageContentPart]]

    @model_validator(mode="after")
    def validate_thinking_parts_role(self):
        if isinstance(self.content, list):
            for part in self.content:
                if isinstance(part, ChatCompletionMessageContentThinkingPart):
                    raise ValueError("thinking content parts are only valid in assistant messages")
        return self


ChatCompletionMessageParam = Union[
    ChatCompletionMessageGenericParam, ChatCompletionMessageUserParam
]


class Function(BaseModel):
    """Function descriptions."""

    description: Optional[str] = Field(default=None, examples=[None])
    name: str
    parameters: Optional[object] = None
    strict: Optional[bool] = None
    key_order: List[str] = Field(default_factory=list, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _capture_key_order(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            data["key_order"] = list(data.keys())
        return data

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Chat templates render the tool schema as given; do not inject fields
        # the client left out or reorder the ones it sent.
        data = handler(self)
        if self.strict is None:
            data.pop("strict", None)
        order = self.key_order
        if order:
            rest = [k for k in data if k not in order]
            data = {k: data[k] for k in order + rest if k in data}
        return data


class Tool(BaseModel):
    """Function wrapper."""

    type: str = Field(default="function", examples=["function"])
    function: Function


class ToolChoiceFuncName(BaseModel):
    """The name of tool choice function."""

    name: Optional[str] = None


class ToolChoice(BaseModel):
    """The tool choice definition."""

    function: ToolChoiceFuncName
    type: Literal["function"] = Field(default="function", examples=["function"])


ReasoningEffortTier = Literal["none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"]


def _alias_off_effort(effort: Any) -> Any:
    """Map "off", Qwen4's documented name for the "none" tier, onto it."""
    return "none" if effort == "off" else effort


# Chat Completions and /v1/tokenize additionally accept a fine-grained float in
# [0.0, 0.99] as an sglang extension (not part of the OpenAI schema, so the
# /v1/responses surface deliberately keeps the string tiers only). Single-sourced
# so these surfaces cannot drift apart.
ReasoningEffortType = Annotated[
    Optional[
        Union[
            ReasoningEffortTier,
            Annotated[float, Field(ge=0.0, le=0.99, allow_inf_nan=False)],
        ]
    ],
    BeforeValidator(_alias_off_effort),
]


def _parse_effort(effort: Any, field: str) -> Union[str, float]:
    effort = _alias_off_effort(effort)
    if isinstance(effort, str) and effort in get_args(ReasoningEffortTier):
        return effort
    if isinstance(effort, (int, float)) and not isinstance(effort, bool):
        return float(effort)
    if isinstance(effort, str):
        # Keep parity with the top-level reasoning_effort field, whose
        # lax union coerces numeric strings; range checks then apply.
        try:
            return float(effort)
        except ValueError as exc:
            raise ValueError(f"invalid {field}: {effort!r}") from exc
    raise ValueError(f"invalid {field}: {effort!r}")


class ChatCompletionRequest(PDRoutingFields):
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/chat/create
    messages: List[ChatCompletionMessageParam]
    model: str = Field(
        default=DEFAULT_MODEL_NAME,
        description="Model name.",
    )
    frequency_penalty: float = 0.0
    # NOTE: OpenAI limits (temperature <= 2, top_logprobs <= 20, logit_bias in
    # [-100, 100], top_logprobs requires logprobs) are deliberately not enforced:
    # SGLang applies these values correctly and existing clients rely on that.
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: bool = False
    top_logprobs: Optional[int] = Field(default=None, ge=0)
    max_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        deprecated="max_tokens is deprecated in favor of the max_completion_tokens field",
        description="The maximum number of tokens that can be generated in the chat completion. ",
    )
    max_completion_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="The maximum number of completion tokens for a chat completion request, "
        "including visible output tokens and reasoning tokens. Input tokens are not included. ",
    )
    n: int = Field(default=1, ge=1, le=OPENAI_MAX_N)
    presence_penalty: float = 0.0
    response_format: Optional[Union[ResponseFormat, StructuralTagResponseFormat]] = None
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    top_p: Optional[float] = None
    user: Optional[str] = None
    tools: Optional[List[Tool]] = Field(default=None, examples=[None])
    tool_choice: Union[ToolChoice, Literal["auto", "required", "none"]] = Field(
        default="auto", examples=["none"]
    )  # noqa
    parallel_tool_calls: bool = True
    return_hidden_states: Union[bool, Literal["last"]] = False
    return_routed_experts: bool = False
    routed_experts_start_len: int = 0
    return_cached_tokens_details: bool = False
    return_spec_tokens_details: bool = False
    return_prompt_token_ids: bool = False
    return_token_ids: bool = False
    return_meta_info: bool = False
    return_input_ids_in_sglext: bool = False
    return_output_ids_in_sglext: bool = False
    return_sampling_mask: bool = False
    sampling_logprobs_mode: Optional[Literal["selected", "support"]] = None
    # Flat output top logprobs in choices[].meta_info (requires return_meta_info);
    # choices[].logprobs top_logprobs are then empty.
    return_flat_raw_output_top_logprobs: bool = False
    # Base64 by default on chat, unlike /generate; false returns plain JSON lists.
    return_flat_raw_top_logprobs_b64: bool = True
    # Flat sampling masks in choices[].meta_info (requires return_meta_info); base64 by default as above.
    return_flat_raw_sampling_mask: bool = False
    return_flat_raw_sampling_mask_b64: bool = True
    reasoning_effort: ReasoningEffortType = Field(
        default=None,
        description="Constrains effort on reasoning for reasoning models. "
        "Accepts string levels ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'ultra', 'max') or a "
        "float in [0.0, 0.99] for fine-grained control. "
        "'none' disables reasoning entirely, 'low' is the least effort, 'high' is the most effort. "
        "Reducing reasoning effort can result in faster responses and fewer tokens used on reasoning "
        "in a response. 'none' defaults thinking and enable_thinking to false in "
        "chat_template_kwargs (unless explicitly overridden). Not supported in the harmony path."
        "'max' is an sglang extension to the OpenAI schema for "
        "models that expose a maximum-effort tier above 'high'; models that don't "
        "support it treat it the same as 'high'.",
    )
    thinking: Optional[Any] = Field(
        default=None,
        description="Thinking config such as {'type': 'adaptive'}. 'type' "
        "(enabled, disabled, adaptive) sets the thinking toggle and 'effort' takes "
        "precedence over reasoning_effort; templates that define a thinking mode "
        "also read the dict itself.",
    )
    task: Optional[Literal["action", "query", "authority", "domain", "title", "read_url"]] = Field(
        default=None,
        description="DeepSeek-V4 quick instruction task. When set, the last "
        "user/developer message is treated as a single-shot classification prompt "
        "and the corresponding task special token (e.g. `<｜domain｜>`) is appended "
        "before generation. Only honored by the dsv4/dsv41 chat encoders; ignored otherwise.",
    )

    # Extra parameters for SRT backend only and will be ignored by OpenAI models.
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    min_tokens: int = 0
    regex: Optional[str] = None
    ebnf: Optional[str] = None
    repetition_penalty: Optional[float] = None
    stop_token_ids: Optional[List[int]] = None
    stop_regex: Optional[Union[str, List[str]]] = None
    no_stop_trim: bool = False
    ignore_eos: bool = False
    num_loops: Optional[int] = None
    continue_final_message: bool = False
    skip_special_tokens: bool = True
    lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None
    session_id: Optional[str] = None
    session_params: Optional[Dict] = None
    separate_reasoning: bool = True
    stream_reasoning: bool = True
    chat_template_kwargs: Optional[Dict] = None

    # SGLang multimodal controls (extensions)
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    use_audio_in_video: bool = False

    images_config: Optional[Dict] = None
    video_config: Optional[Dict] = None
    # Per-request processor overrides; MiniCPM-V 4.7 reads them (downsample_mode,
    # max_slice_nums), flattening images_/videos_kwargs into one request-wide profile.
    # Unlimited-OCR v2 reads them as defaults under images_config.
    mm_processor_kwargs: Optional[Dict] = None
    # Removed features: the DocSplitOptions model.
    doc_split_options: Optional[Dict] = None

    # Custom logit processor for advanced sampling control
    custom_logit_processor: Optional[Union[List[Optional[str]], str]] = None
    custom_params: Optional[Dict] = None
    watermark: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Per-request watermark settings: enabled, key, and context_window. "
            "A key implicitly enables watermarking."
        ),
    )

    # Pre-computed prompt token IDs: when provided, bypasses chat template
    # tokenization entirely.  Messages are still used to derive stop tokens
    # and tool_call_constraint.
    input_ids: Optional[List[int]] = None

    # For request id
    rid: Optional[Union[List[str], str]] = None
    # Extra key for caller-defined request classification
    extra_key: Optional[Union[List[str], str]] = None
    # Cache salt for request caching
    cache_salt: Optional[Union[List[str], str]] = None
    # Priority for the request
    priority: Optional[int] = None

    # OpenAI/SGLang default sampling parameters
    _DEFAULT_SAMPLING_PARAMS = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }

    @model_validator(mode="before")
    @classmethod
    def set_tool_choice_default(cls, values):
        # Removed features: message-level tools, which also make "auto" the default.
        if isinstance(values, dict) and values.get("tool_choice") is None:
            values = {**values, "tool_choice": "none" if values.get("tools") is None else "auto"}
        return values

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def validate_reasoning_effort_type(cls, value):
        if isinstance(value, bool):
            raise ValueError("reasoning_effort must not be a boolean")
        return value

    @field_validator("max_tokens", "max_completion_tokens", mode="before")
    @classmethod
    def validate_output_limit_type(cls, value, info):
        # Lax int parsing would read a boolean as a 0- or 1-token limit.
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must not be a boolean")
        return value

    @model_validator(mode="wrap")
    @classmethod
    def normalize_reasoning_inputs(cls, values, handler):
        if not isinstance(values, dict):
            return handler(values)
        values = values.copy()
        r = values.get("reasoning")
        thinking = None

        if r is not None and isinstance(r, dict):
            effort = r.get("effort")
            if effort is None:
                effort = r.get("reasoning_effort")
            if effort is not None:
                values["reasoning_effort"] = _parse_effort(effort, "reasoning effort")

            enabled = r.get("enabled") if r.get("enabled") is not None else r.get("enable", False)
            if isinstance(enabled, str):
                enabled = enabled.strip().lower() in {"1", "true", "yes", "y", "on"}
            if enabled:
                thinking = True

        # thinking.effort outranks reasoning.effort and reasoning_effort;
        # chat_template_kwargs still wins, since renderers only fill unset keys.
        thinking_type = None
        thinking_config = values.get("thinking")
        if isinstance(thinking_config, dict):
            thinking_effort = thinking_config.get("effort")
            if thinking_effort is not None:
                values["reasoning_effort"] = _parse_effort(thinking_effort, "thinking effort")
            thinking_type = thinking_config.get("type")

        effort = _alias_off_effort(values.get("reasoning_effort"))
        if effort is not None:
            thinking = effort != "none"
        if thinking_type is not None:
            thinking = thinking_type != "disabled"
        elif isinstance(thinking_config, dict) and thinking is None:
            thinking = True

        # Removed features: the Qwen4 record of thinking enabled by an effort.
        if thinking is not None:
            supplied_kwargs = values.get("chat_template_kwargs")
            ctk = dict(supplied_kwargs) if isinstance(supplied_kwargs, dict) else {}
            # different models check different keys:
            # - "thinking" for deepseek-v3, kimi_k2
            # - "enable_thinking" for qwen3, glm45, nemotron_3, interns1
            ctk.setdefault("thinking", thinking)
            ctk.setdefault("enable_thinking", thinking)
            values["chat_template_kwargs"] = ctk

        return handler(values)

    @model_validator(mode="before")
    @classmethod
    def set_json_schema(cls, values):
        response_format = values.get("response_format")
        if not response_format:
            return values

        if response_format.get("type") != "json_schema":
            return values

        schema = response_format.pop("schema", None)
        json_schema = response_format.get("json_schema")

        if json_schema:
            return values

        if schema is not None:
            if not isinstance(schema, dict):
                raise ValueError("response_format.schema must be a JSON object")
            name_ = schema.get("title", "Schema")
            strict_ = None
            # A missing key is fine; an explicit null is as invalid as a list.
            properties = schema.get("properties", {})
            if not isinstance(properties, dict):
                raise ValueError("response_format.schema.properties must be a JSON object")
            # Only a model field's subschema doubles as the strict switch.
            if isinstance(properties.get("strict"), dict):
                item = properties.pop("strict")
                strict_ = bool(item.get("default", False))

            response_format["json_schema"] = {
                "name": name_,
                "schema": schema,
                "strict": strict_,
            }

        return values

    @property
    def effective_max_tokens(self) -> Optional[int]:
        """Prefer max_completion_tokens when set, including an explicit zero."""
        return (
            self.max_completion_tokens
            if self.max_completion_tokens is not None
            else self.max_tokens
        )

    def to_sampling_params(
        self,
        stop: List[str],
        model_generation_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Convert request to sampling parameters.
        Priority: user value > model generation_config > OpenAI defaults
        """

        def get_param(param_name: str):
            value = getattr(self, param_name)
            if value is None:
                return model_generation_config.get(
                    param_name, self._DEFAULT_SAMPLING_PARAMS[param_name]
                )
            return value

        # Removed features: sampling parameters that loopsgl's sampler does not have, which
        # _validate_request rejects when a request sets them.
        sampling_params = {
            "temperature": get_param("temperature"),
            "max_new_tokens": self.effective_max_tokens,
            "stop": stop,
            "top_p": get_param("top_p"),
            "top_k": get_param("top_k"),
            "no_stop_trim": self.no_stop_trim,
            "ignore_eos": self.ignore_eos,
            "skip_special_tokens": self.skip_special_tokens,
            "sampling_seed": self.seed,
            "num_loops": self.num_loops,
        }

        return sampling_params


class ChatMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.tool_calls is None:
            data.pop("tool_calls", None)
        return data


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[
        Literal[
            "stop",
            "length",
            "tool_calls",
            "content_filter",
            "function_call",
            "abort",
            "server_interrupted",
        ]
    ] = None
    matched_stop: Union[None, int, str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info: SerializationInfo):
        data = handler(self)
        # Without the context, null keys stay: OpenAI SDK clients read
        # reasoning_content as an attribute.
        if _is_stream_delta(info):
            return {k: v for k, v in data.items() if v is not None}
        return data


class ChatCompletionResponseStreamChoice(BaseModel):
    index: int
    delta: DeltaMessage
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[
        Literal[
            "stop",
            "length",
            "tool_calls",
            "content_filter",
            "function_call",
            "abort",
            "server_interrupted",
        ]
    ] = None
    matched_stop: Union[None, int, str] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.delta.tool_calls is None:
            data["delta"].pop("tool_calls", None)
        return data


class ChatCompletionStreamResponse(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None


@dataclass
class MessageProcessingResult:
    prompt: str
    prompt_ids: Union[str, List[int]]
    stop: List[str]


OpenAIServingRequest = Union[ChatCompletionRequest, CompletionRequest]


class ToolCallProcessingResult(NamedTuple):
    """Result of processing tool calls in a response."""

    tool_calls: Optional[List[Any]]  # List of ToolCall objects or None if parsing failed
    remaining_text: str  # Text remaining after parsing tool calls
    finish_reason: Dict[str, Any]  # Updated finish reason dictionary
