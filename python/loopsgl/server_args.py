from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, fields
from functools import cached_property
from typing import Any, List, Tuple

from loopsgl.core import LoopParams
from loopsgl.distributed import DistributedInfo
from loopsgl.managers.scheduler_components.config import (
    HICACHE_WRITE_POLICIES,
    CDBConfig,
    SchedulerConfig,
)
from loopsgl.models.config import get_and_verify_dtype
from loopsgl.utils import init_logger
from loopsgl.utils.hf_transformers import (
    get_config,
    get_generation_config,
    parse_model_override_args,
)


@dataclass(frozen=True)
class ServerArgs(SchedulerConfig):
    server_host: str = "127.0.0.1"
    server_port: int = 1919
    silent_output: bool = False
    completion_template: str | None = None
    default_chat_template_kwargs: dict[str, Any] | None = None
    inkling2_tool_call_author_name_mode: str | None = None
    tool_call_parser: str | None = None
    trust_request_chat_template: bool = False
    allow_auto_truncate: bool = False
    stream_response_default_include_usage: bool = False
    enable_cache_report: bool = False
    skip_server_warmup: bool = False
    sampling_defaults: str = "model"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sampling_defaults not in ("openai", "model"):
            raise ValueError("--sampling-defaults must be 'openai' or 'model'")
        if self.default_chat_template_kwargs is not None and not isinstance(
            self.default_chat_template_kwargs, dict
        ):
            raise ValueError("--default-chat-template-kwargs must decode to a JSON object")

    @cached_property
    def hf_generation_config(self):
        return get_generation_config(self.model_path)

    # Adapted from SGLang main (commit 833eee7): python/sglang/srt/configs/model_config.py.
    # Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
    # Global context: a method of ServerArgs, where SGLang's ModelConfig holds
    # sampling_defaults and the generation config.
    # Added: top_k 0, which Transformers reads as no top-k filtering, becomes -1.
    def get_default_sampling_params(self) -> dict[str, Any]:
        """
        Get default sampling parameters from the model's generation config.

        This method returns non-default sampling parameters from the model's
        generation_config.json when sampling_defaults is set to "model".

        Returns:
            A dictionary containing the non-default sampling parameters.
        """
        if self.sampling_defaults != "model":
            return {}

        if self.hf_generation_config is None:
            return {}

        config = self.hf_generation_config.to_dict()

        available_params = [
            "repetition_penalty",
            "temperature",
            "top_k",
            "top_p",
            "min_p",
        ]

        default_sampling_params = {
            p: config.get(p) for p in available_params if config.get(p) is not None
        }

        # Added: SGLang's sampling parameters reject top_k 0; loopsgl's take -1 for no limit.
        if default_sampling_params.get("top_k") == 0:
            default_sampling_params["top_k"] = -1

        return default_sampling_params

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser) -> None:
        """Add server and engine options to a shared argument parser."""
        _add_cli_args(parser)

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> ServerArgs:
        """Resolve server and engine options from a parsed namespace."""
        return _from_cli_args(args)[0]


def _reasoning_parser_choices() -> List[str]:
    # Importing the registry here would load the parsers in every process that parses
    # arguments; a plugin that registered a parser has already imported it.
    module = sys.modules.get("loopsgl.parser.reasoning_parser")
    if module is not None:
        return list(module.ReasoningParser.DetectorMap)
    from loopsgl.parser.reasoning_parser_names import REASONING_PARSER_NAMES

    return list(REASONING_PARSER_NAMES)


def _tool_call_parser_choices() -> List[str]:
    module = sys.modules.get("loopsgl.function_call.function_call_parser")
    if module is not None:
        return list(module.FunctionCallParser.ToolCallParserEnum)
    from loopsgl.function_call.parser_names import TOOL_CALL_PARSER_NAMES

    return list(TOOL_CALL_PARSER_NAMES)


def _add_cli_args(parser: argparse.ArgumentParser) -> None:
    from loopsgl.attention import validate_attn_backend
    from loopsgl.moe import SUPPORTED_MOE_BACKENDS

    parser.add_argument(
        "--model-path",
        "--model",
        type=str,
        required=True,
        help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
    )

    parser.add_argument(
        "--json-model-override-args",
        type=str,
        default=ServerArgs.json_model_override_args,
        help="A dictionary in JSON string format used to override default model configurations.",
    )

    parser.add_argument(
        "--completion-template",
        type=str,
        default=ServerArgs.completion_template,
        help="The builtin completion template name or the path of the completion template file. "
        "Used by /v1/completions requests with a suffix, for code completion.",
    )

    parser.add_argument(
        "--default-chat-template-kwargs",
        type=json.loads,
        default=ServerArgs.default_chat_template_kwargs,
        help="Default chat template kwargs as a JSON object (e.g. enable_thinking). "
        "Per-request chat_template_kwargs takes precedence.",
    )

    parser.add_argument(
        "--inkling2-tool-call-author-name-mode",
        type=str,
        choices=["tool_name", "independent", "drop_name"],
        default=ServerArgs.inkling2_tool_call_author_name_mode,
        help="The tool-call header an inkling2 checkpoint writes, which chat prompts render past "
        "tool calls with, between <|message_model|> and <|content_invoke_tool_json|>. "
        "'tool_name': the tool's name (Inkling-2-Mini). 'independent': the assistant message's "
        "own name, empty when it has none. 'drop_name': assistant message names are dropped, so "
        "the header is always empty. Default: the checkpoint's config.json "
        "text_config.tool_call_author_name_mode, else 'tool_name'. Other models ignore it.",
    )

    parser.add_argument(
        "--trust-request-chat-template",
        action="store_true",
        default=ServerArgs.trust_request_chat_template,
        help="Allow a request to override the server chat template via its chat_template_kwargs. "
        "Off by default for safety.",
    )

    parser.add_argument(
        "--allow-auto-truncate",
        action="store_true",
        default=ServerArgs.allow_auto_truncate,
        help="Allow automatically truncating requests that exceed the maximum input length "
        "instead of returning an error.",
    )

    reasoning_parser_choices = _reasoning_parser_choices()
    parser.add_argument(
        "--reasoning-parser",
        type=str,
        choices=reasoning_parser_choices,
        default=ServerArgs.reasoning_parser,
        help=f"Specify the parser for reasoning models. "
        f"Options include: {reasoning_parser_choices}.",
    )

    tool_call_parser_choices = _tool_call_parser_choices()
    parser.add_argument(
        "--tool-call-parser",
        type=str,
        choices=tool_call_parser_choices,
        default=ServerArgs.tool_call_parser,
        help=f"Specify the parser for handling tool-call interactions. "
        f"Options include: {tool_call_parser_choices}.",
    )

    parser.add_argument(
        "--sampling-defaults",
        type=str,
        choices=["openai", "model"],
        default=ServerArgs.sampling_defaults,
        help="Where to get default sampling parameters. "
        "'openai' uses SGLang/OpenAI defaults (temperature=1.0, top_p=1.0, etc.). "
        "'model' uses the model's generation_config.json to get the recommended "
        "sampling parameters if available. Default is 'model'.",
    )

    parser.add_argument(
        "--stream-response-default-include-usage",
        action="store_true",
        default=ServerArgs.stream_response_default_include_usage,
        help="Include usage in every streaming response "
        "(even when stream_options is not specified).",
    )

    parser.add_argument(
        "--enable-cache-report",
        action="store_true",
        default=ServerArgs.enable_cache_report,
        help="Return number of cached tokens in usage.prompt_tokens_details "
        "for each openai request.",
    )

    parser.add_argument(
        "--skip-server-warmup",
        action="store_true",
        default=ServerArgs.skip_server_warmup,
        help="If set, skip warmup.",
    )

    # --- Looped model specific arguments ---
    parser.add_argument(
        "--scheduler",
        choices=["cb", "cdb"],
        default=ServerArgs.scheduler,
        help="Batching policy. Defaults to CDB when --exit-threshold is supplied, otherwise CB. "
        "CDB allows depth-adaptive inference for looped models.",
    )

    parser.add_argument(
        "--loop-steps",
        type=int,
        default=LoopParams.loop_steps,
        help="Number of recurrent core steps. Defaults to the model's configured depth.",
    )

    parser.add_argument(
        "--prefill-loop-steps",
        type=int,
        default=LoopParams.prefill_loop_steps,
        help="Recurrent steps for prompt processing. Defaults to --loop-steps.",
    )

    parser.add_argument(
        "--loop-cache-policy",
        choices=["depth_indexed", "shared", "last_exited"],
        default=ServerArgs.loop_cache_policy,
        help="KV cache policy for recurrent core layers of looped models. "
        "Defaults to depth_indexed for CB and last_exited for CDB (shared for Dory 2.0). "
        "Prelude and coda layers keep one KV cache slot each. "
        "Depth-indexed gives each loop step its own KV cache slot (only for CB with equal prompt and decode depths). "
        "Shared-cache gives each loop step only one KV cache slot that gets overwritten by each loop step (for CDB and CB). "
        "Last-exited gives each loop step its own KV cache slot, skipped depths from early exits or shorter prompts free memory and later steps attend to the last exited loop cache "
        "(for CDB, and for CB with a shorter prompt depth).",
    )

    parser.add_argument(
        "--exit-threshold",
        type=float,
        default=LoopParams.exit_threshold,
        help="Exit threshold for depth-adaptive looped models (CDB only). Disabled unless explicitly supplied.",
    )

    # CDB scheduler arguments.
    parser.add_argument(
        "--disable-lookahead-exit",
        action="store_true",
        default=CDBConfig.disable_lookahead_exit,
        help="Debugging: disable one-step exit lookahead. This is substantially slower because "
        "the GPU waits for CPU gate evaluation after every loop step.",
    )

    parser.add_argument(
        "--cpp-scheduler",
        nargs="?",
        choices=["immediate", "lookahead"],
        const="immediate",
        default=CDBConfig.cpp_scheduler,
        help="Schedule loop steps on a C++ thread. By default, it applies each exit before the next "
        "step; 'lookahead' keeps lookahead exits. Requires one GPU, FlashAttention, refill, an "
        "exit threshold, and CUDA graphs up to --max-running-requests. Batches requesting "
        "log-probabilities, forced decoding, or seeded sampling fall back to the Python scheduler "
        "with the same exit policy.",
    )

    parser.add_argument(
        "--refill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refill mode of the CDB paper. Keeps recurrent core batch size large and is usually faster than no-refill.",
    )

    parser.add_argument(
        "--min-coda-batch-size",
        type=int,
        default=CDBConfig.min_coda_batch_size,
        help="Minimum CDB-refill coda batch before executing the coda.",
    )
    # --- End of looped model specific arguments ---

    parser.add_argument(
        "--dtype",
        type=str.lower,
        default="auto",
        choices=["auto", "half", "float16", "float", "float32", "bfloat16"],
        help="Data type for model weights and activations. 'auto' uses the checkpoint dtype, "
        "converting FP32 or missing dtype metadata to FP16. "
        "'half' and 'float' are aliases for FP16 and FP32.",
    )

    parser.add_argument(
        "--tensor-parallel-size",
        "--tp-size",
        type=int,
        default=1,
        help="The tensor parallelism size.",
    )

    parser.add_argument(
        "--max-running-requests",
        type=int,
        dest="max_running_req",
        default=ServerArgs.max_running_req,
        help="The maximum number of running requests.",
    )

    parser.add_argument(
        "--schedule-policy",
        type=str,
        default=ServerArgs.schedule_policy,
        choices=["lpm", "fcfs"],
        help="Order of the waiting requests: first come first serve, or longest cached prefix "
        "first, which needs the radix cache and may delay requests without a cached prefix.",
    )

    parser.add_argument(
        "--min-free-slots-delay",
        type=int,
        default=ServerArgs.min_free_slots_delay,
        help="Hold new prefills until at least N request slots are available.",
    )

    parser.add_argument(
        "--watermark",
        type=float,
        default=ServerArgs.watermark,
        help="Fraction of physical KV cache capacity to keep available when admitting new requests.",
    )

    parser.add_argument(
        "--admission-policy",
        choices=["new_token_ratio", "greedy"],
        default=ServerArgs.admission_policy,
        help="How prefill admission charges future decode tokens. 'new_token_ratio', as in "
        "SGLang, reserves the remaining max_new_tokens of every request, scaled by a ratio "
        "that decays while decoding runs without retraction (1.0 for ignore_eos requests). "
        "'greedy' reserves only the prompt and the next decode step.",
    )

    parser.add_argument(
        "--schedule-conservativeness",
        type=float,
        default=ServerArgs.schedule_conservativeness,
        help="How conservative the schedule policy is. A larger value means more conservative "
        "scheduling. Use a larger value if you see requests being retracted frequently. "
        "Scales the initial new-token ratio of --admission-policy new_token_ratio.",
    )

    parser.add_argument(
        "--retraction-mode",
        choices=["none", "recompute", "offload"],
        default=ServerArgs.retraction_mode,
        help="Handle KV pressure by CPU offloading, recomputation, or failing with none. "
        "For CDB note: Recompute retraction can compute a different KV cache entry for shared KV cache policies.",
    )

    parser.add_argument(
        "--retraction-cpu-memory-gb",
        type=float,
        default=ServerArgs.retraction_cpu_memory_gb,
        help="Maximum CPU KV backup memory per worker in GiB.",
    )

    parser.add_argument(
        "--max-seq-len-override",
        type=int,
        default=ServerArgs.max_seq_len_override,
        help="The maximum sequence length override.",
    )

    parser.add_argument(
        "--memory-ratio",
        type=float,
        default=ServerArgs.memory_ratio,
        help="Fraction of initially free GPU memory to budget for model weights, runtime buffers, "
        "and KV cache. Remaining initialization allocations and decode graphs need extra headroom.",
    )

    assert ServerArgs.use_dummy_weight == False
    parser.add_argument(
        "--dummy-weight",
        action="store_true",
        dest="use_dummy_weight",
        help="Use dummy weights for testing.",
    )

    assert ServerArgs.use_pynccl == True
    parser.add_argument(
        "--disable-pynccl",
        action="store_false",
        dest="use_pynccl",
        help="Disable PyNCCL for tensor parallelism.",
    )

    parser.add_argument(
        "--host",
        type=str,
        dest="server_host",
        default=ServerArgs.server_host,
        help="The host address for the server.",
    )

    parser.add_argument(
        "--port",
        type=int,
        dest="server_port",
        default=ServerArgs.server_port,
        help="The port number for the server to listen on.",
    )

    parser.add_argument(
        "--nccl-port",
        type=int,
        default=ServerArgs.nccl_port,
        help="The port for distributed initialization. Defaults to an available localhost port.",
    )

    parser.add_argument(
        "--cuda-graph-max-bs",
        "--graph",
        type=int,
        default=ServerArgs.cuda_graph_max_bs,
        help="The maximum batch size for CUDA graph capture. None means auto-tuning based on the GPU memory.",
    )

    parser.add_argument(
        "--cuda-graph-backend-prefill",
        choices=["full", "breakable", "disabled"],
        default=ServerArgs.cuda_graph_backend_prefill,
        help="Prefill graph backend. Full graphs capture the whole transformer body and need a model with "
        "short convolutions, where they are the default. Breakable graphs, the default of other models, "
        "keep attention eager. Both process logits eagerly.",
    )
    parser.add_argument(
        "--cuda-graph-bs-prefill",
        nargs="+",
        type=int,
        default=ServerArgs.cuda_graph_bs_prefill,
        help="Total query-token buckets to capture for prefill.",
    )
    parser.add_argument(
        "--cuda-graph-max-bs-prefill",
        type=int,
        default=ServerArgs.cuda_graph_max_bs_prefill,
        help="Maximum prefill graph query-token count. Defaults to the prefill token budget.",
    )

    parser.add_argument(
        "--max-prefill-tokens",
        type=int,
        default=ServerArgs.max_prefill_tokens,
        help="Stop admitting requests when a prefill batch reaches this token budget.",
    )

    parser.add_argument(
        "--chunked-prefill-size",
        type=int,
        default=ServerArgs.chunked_prefill_size,
        help="Token budget for chunked prefill batches (default: 8192). "
        "Use -1 to keep each prompt whole.",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=ServerArgs.max_total_tokens,
        help="KV cache token capacity. For last-exited KV, capacity assumes full depth; "
        "early exits allow more tokens to fit. Defaults to automatic memory-based sizing.",
    )

    parser.add_argument(
        "--page-size",
        type=int,
        default=ServerArgs.page_size,
        help="Set the page size for system management.",
    )

    parser.add_argument(
        "--kv-cache-dtype",
        choices=["auto", "mxfp8"],
        default=ServerArgs.kv_cache_dtype,
        help='Data type for the KV cache. "auto" uses the model data type. "mxfp8" stores FP8 with '
        "one scale per 32 elements, for Inkling 2 on Hopper GPUs (SM90).",
    )

    parser.add_argument(
        "--attention-backend",
        "--attn",
        type=validate_attn_backend,
        default=ServerArgs.attention_backend,
        help="The attention backend to use. If two backends are specified,"
        " the first one is used for prefill and the second one for decode.",
    )

    parser.add_argument(
        "--model-source",
        type=str,
        default="huggingface",
        choices=["huggingface", "modelscope"],
        help="The source to download model from. Either 'huggingface' or 'modelscope'.",
    )

    parser.add_argument(
        "--cuda-event-timing",
        dest="enable_cuda_event_timing",
        action=argparse.BooleanOptionalAction,
        default=ServerArgs.enable_cuda_event_timing,
        help="Record compute-stream phase times with CUDA events.",
    )

    parser.add_argument(
        "--decode-log-interval",
        type=int,
        default=ServerArgs.decode_log_interval,
        help="The log reporting interval (in decode iterations) for decode batches. "
        "CDB reports recurrent and coda batches at this interval independently.",
    )

    parser.add_argument(
        "--disable-radix-cache",
        action="store_true",
        default=ServerArgs.disable_radix_cache,
        help="Disable prefix caching.",
    )

    parser.add_argument(
        "--enable-hierarchical-cache",
        "--enable-hicache",
        action="store_true",
        default=ServerArgs.enable_hierarchical_cache,
        help="Keep copies of cached prefixes in CPU memory, and load them back when a request "
        "needs a prefix that was evicted from the GPU.",
    )

    parser.add_argument(
        "--hicache-ratio",
        type=float,
        default=ServerArgs.hicache_ratio,
        help="The ratio of the size of the host KV cache memory pool to the size of the device "
        "pool. Defaults to 2.0, or to what fits in 80%% of the available host memory.",
    )

    parser.add_argument(
        "--hicache-size",
        type=int,
        default=ServerArgs.hicache_size,
        help="The size of the host KV cache memory pool in gigabytes per rank, which overrides "
        "--hicache-ratio.",
    )

    parser.add_argument(
        "--hicache-write-policy",
        type=str,
        choices=list(HICACHE_WRITE_POLICIES),
        default=ServerArgs.hicache_write_policy,
        help="When prefixes are copied to the host: at their insertion (write_through), at their "
        "second use (write_through_selective), or at their eviction from the GPU (write_back).",
    )

    parser.add_argument(
        "--swa-full-tokens-ratio",
        type=float,
        default=ServerArgs.swa_full_tokens_ratio,
        help="The ratio of SWA layer KV tokens / full layer KV tokens, regardless of the number "
        "of swa:full layers. It should be between 0 and 1. E.g. 0.5 means if each swa layer has "
        "50 tokens, then each full layer has 100 tokens.",
    )

    parser.add_argument(
        "--max-mamba-cache-size",
        type=int,
        default=ServerArgs.max_mamba_cache_size,
        help="The number of state checkpoints that the prefix cache can hold for a model with "
        "short convolutions or gated delta products. By default three per running request, as far "
        "as the memory allows.",
    )

    parser.add_argument(
        "--mamba-ssm-dtype",
        type=str,
        default=ServerArgs.mamba_ssm_dtype,
        choices=["float32", "bfloat16"],
        help="The data type of the recurrent states of Dory 2.0. bfloat16 halves their memory and "
        "speeds up decoding, but its rounding errors add up over long outputs.",
    )

    parser.add_argument(
        "--disable-hybrid-swa-memory",
        action="store_true",
        default=ServerArgs.disable_hybrid_swa_memory,
        help="Disable the hybrid SWA memory pool.",
    )

    parser.add_argument(
        "--moe-backend",
        default=ServerArgs.moe_backend,
        choices=["auto"] + SUPPORTED_MOE_BACKENDS.supported_names(),
        help="The MoE backend to use.",
    )

    parser.add_argument(
        "--shell-mode",
        action="store_true",
        help="Run the server in shell mode.",
    )


def _from_cli_args(args: argparse.Namespace, run_shell: bool = False) -> Tuple[ServerArgs, bool]:
    attrs = {attr.name for attr in fields(ServerArgs)}
    attrs.update({"shell_mode", "model_source", "tensor_parallel_size"})
    kwargs = {key: value for key, value in vars(args).items() if key in attrs}
    kwargs["loop_params"] = LoopParams(
        loop_steps=args.loop_steps,
        exit_threshold=args.exit_threshold,
        prefill_loop_steps=args.prefill_loop_steps,
    )
    kwargs["cdb_config"] = CDBConfig(
        refill=args.refill,
        min_coda_batch_size=args.min_coda_batch_size,
        disable_lookahead_exit=args.disable_lookahead_exit,
        cpp_scheduler=args.cpp_scheduler,
    )

    # resolve some arguments
    run_shell |= kwargs.pop("shell_mode")
    if run_shell:
        kwargs["cuda_graph_max_bs"] = 1
        kwargs["max_running_req"] = 1
        kwargs["silent_output"] = True

    if kwargs["model_path"].startswith("~"):
        kwargs["model_path"] = os.path.expanduser(kwargs["model_path"])

    if kwargs["model_source"] == "modelscope":
        model_path = kwargs["model_path"]
        if not os.path.isdir(model_path):
            from modelscope import snapshot_download

            ignore_patterns = []
            if kwargs["use_dummy_weight"]:
                ignore_patterns = ["*.bin", "*.safetensors", "*.pt", "*.ckpt"]
            model_path = snapshot_download(model_path, ignore_patterns=ignore_patterns)
            kwargs["model_path"] = model_path
    del kwargs["model_source"]

    kwargs["dtype"] = get_and_verify_dtype(
        get_config(
            kwargs["model_path"], parse_model_override_args(kwargs["json_model_override_args"])
        ).get_text_config(),
        kwargs["dtype"],
    )
    kwargs["tp_info"] = DistributedInfo(0, kwargs["tensor_parallel_size"])
    del kwargs["tensor_parallel_size"]

    result = ServerArgs(**kwargs)
    logger = init_logger(__name__)
    logger.info(f"Parsed arguments:\n{result}")
    return result, run_shell


def parse_args(
    args: List[str], run_shell: bool = False, *, prog: str | None = None
) -> Tuple[ServerArgs, bool]:
    """Parse server options and resolve interactive shell settings."""
    parser = argparse.ArgumentParser(prog=prog, description="LoopSGL Server Arguments")
    ServerArgs.add_cli_args(parser)
    return _from_cli_args(parser.parse_args(args), run_shell=run_shell)
