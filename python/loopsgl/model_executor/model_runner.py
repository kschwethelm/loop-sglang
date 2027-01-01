from __future__ import annotations

import math
from datetime import timedelta
from functools import partial
from typing import Any, NamedTuple, Tuple

import torch

from loopsgl.attention import create_attention_backend
from loopsgl.attention.selector import select_attention_backend
from loopsgl.core import Context, ForwardBatch, Req, SamplingParams, set_global_ctx
from loopsgl.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info
from loopsgl.kvcache import create_kvcache_pool, create_token_to_kv_pool_allocator
from loopsgl.kvcache.mha_pool import MHAKVCacheMXFP8
from loopsgl.kvcache.sconv_pool import (
    GDPStateType,
    RecurrentStatePool,
    SconvStatePool,
    sconv_track_interval,
)
from loopsgl.layers.logits_processor import LogitsProcessorOutput
from loopsgl.model_loader import get_model
from loopsgl.models.looped.base import BaseLoopedModel
from loopsgl.moe import create_moe_backend
from loopsgl.utils import div_ceil, div_even, init_logger, profile_range

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory, mem_GB
from .prefill_graph import PrefillGraphRunner
from .sample import BatchSamplingArgs, Sampler

logger = init_logger(__name__)

# As in SGLang's kv_cache_configurator.py.
MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO = 3
MAMBA_FULL_MEMORY_RATIO = 0.9


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event
    logits_output: LogitsProcessorOutput | None = None


class ModelRunner:
    """Execute model batches and own GPU resources for one tensor-parallel rank."""

    def __init__(self, config: EngineConfig) -> None:
        if config.loop_cache_policy not in ("depth_indexed", "shared", "last_exited"):
            raise ValueError(
                "loop_cache_policy must be 'depth_indexed', 'shared', or 'last_exited'"
            )
        assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        self.device = torch.device(f"cuda:{config.tp_info.rank}")
        torch.cuda.set_device(self.device)
        _adjust_config(config)
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        init_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= Model initialization ========================
        self.model = get_model(engine_config=config)
        self.num_kv_layers = config.model_config.num_layers
        if isinstance(self.model.model, BaseLoopedModel):
            self.model.model.loop_cache_policy = config.loop_cache_policy
            self.num_kv_layers = self.model.model.num_kv_layers
            logger.info_rank0(
                f"Loop steps: decode={self.model.model.loop_steps}, "
                f"prefill={self.model.model.prefill_loop_steps}"
            )
        elif config.loop_cache_policy != "depth_indexed":
            raise ValueError(
                f"KV cache policy {config.loop_cache_policy!r} requires a looped model"
            )
        if config.model_config.is_moe:
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(config.moe_backend)
        self._init_hybrid_swa(config)
        self._init_recurrent_states(config, init_free_memory)
        self._init_runtime_buffers(config, init_free_memory)
        self.prefill_graph_runner = PrefillGraphRunner(
            model=self.model,
            config=config,
            device=self.device,
            stream=self.stream,
            tp_cpu_group=self.tp_cpu_group,
        )

        # ======================= KV cache initialization ========================
        self.num_pages = self._determine_num_pages(init_free_memory, config)
        num_tokens = self.num_pages * config.page_size
        pool_kwargs: dict[str, Any] = {}
        if self.is_hybrid_swa:
            pool_kwargs = {
                "swa_attention_layer_ids": self.swa_attention_layer_ids,
                "full_attention_layer_ids": self.full_attention_layer_ids,
                "num_swa_pages": self.num_swa_pages + 1,  # +1 for reserved padding page 0
            }
        elif config.loop_cache_policy == "last_exited":
            assert isinstance(self.model.model, BaseLoopedModel)
            pool_kwargs = {
                "core_start": self.model.model.num_prelude_layers,
                "core_end": self.model.model.num_prelude_layers + self.model.model.num_core_layers,
                "loop_steps": self.model.model.loop_steps,
            }
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=config.model_config,
            num_kv_layers=self.num_kv_layers,
            num_pages=self.num_pages + 1,  # +1 for reserved padding page 0
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
            kv_cache_dtype=config.kv_cache_dtype,
            **pool_kwargs,
        )
        self.token_to_kv_pool_allocator = create_token_to_kv_pool_allocator(
            num_tokens, config.page_size, self.device, self.kv_cache
        )

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        aligned_max_seq_len = _align_up_32(self.max_seq_len)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )

        # ======================= Attention & MoE backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        if config.model_config.has_gdp_state:
            from loopsgl.attention.gdp_backend import GDPHybridAttnBackend

            self.ctx.attn_backend = self.attn_backend = GDPHybridAttnBackend(
                self.attn_backend, self.sconv_state_pool, self.model.model.num_householder
            )
        elif self.sconv_state_pool is not None:
            from loopsgl.attention.inkling_sconv_backend import ShortConvHybridAttnBackend

            self.ctx.attn_backend = self.attn_backend = ShortConvHybridAttnBackend(
                self.attn_backend, self.sconv_state_pool
            )

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= Graph capture initialization ========================
        self.dummy_req = Req(
            uid=-1,
            origin_input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        self.dummy_req.device_len = 1
        self.dummy_req.kv.req_pool_idx = config.max_running_req
        self.page_table[self.dummy_req.kv.req_pool_idx].zero_()  # point to padding slot 0
        self.prefill_graph_runner.capture_full(self.attn_backend, aligned_max_seq_len)
        self.graph_runner = self._create_graph_runner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=init_free_memory,
            max_seq_len=aligned_max_seq_len,
            dummy_req=self.dummy_req,
            pool=self.prefill_graph_runner.pool,
        )

    def _init_hybrid_swa(self, config: EngineConfig) -> None:
        """Split KV cache layers into full and sliding-window pools, as SGLang's ModelConfig does."""
        self.sliding_window_size = config.model_config.sliding_window_size
        self.is_hybrid_swa = False
        self.swa_attention_layer_ids: list[int] = []
        self.full_attention_layer_ids: list[int] = []
        self.num_swa_pages = 0
        model = self.model.model
        if (
            config.disable_hybrid_swa_memory
            or self.sliding_window_size < 0
            or not isinstance(model, BaseLoopedModel)
        ):
            return
        if reason := config.hybrid_swa_unsupported_reason(config.model_config.has_sconv_state):
            logger.info_rank0(f"Disable hybrid SWA memory: it does not support {reason}.")
            return
        swa_ids, full_ids = model.get_hybrid_layer_ids()
        if not swa_ids or not full_ids:
            return
        capability = torch.cuda.get_device_capability(self.device)
        backends = config.attention_backend.split(",")
        if "trtllm" in backends or ("fa" in backends and capability[0] >= 10):
            # The TRT-LLM and FA4 paths have no translated SWA page tables yet.
            logger.info_rank0(
                "Disable hybrid SWA memory: it supports the FA3 and FlashInfer attention "
                f"backends, not {config.attention_backend} on SM{capability[0]}{capability[1]}."
            )
            return
        self.is_hybrid_swa = True
        self.swa_attention_layer_ids, self.full_attention_layer_ids = swa_ids, full_ids

    def _init_recurrent_states(self, config: EngineConfig, free_memory: int) -> None:
        """Allocate the recurrent layer states before computing the KV memory budget."""
        self.sconv_state_pool: RecurrentStatePool | None = None
        if config.model_config.has_gdp_state:
            self._init_gdp_states(config, free_memory)
        elif config.model_config.has_sconv_state:
            self._init_sconv_states(config)

    def _init_gdp_states(self, config: EngineConfig, free_memory: int) -> None:
        from loopsgl.kernel.triton.gdp_chunk_prefill import checkpoint_interval

        model = self.model.model
        shapes = model.gdp_state_shapes()
        dtypes = {
            GDPStateType.SSM: getattr(torch, config.mamba_ssm_dtype),
            GDPStateType.CONV: self.dtype,
        }
        num_checkpoints = 0
        if not getattr(config, "disable_radix_cache", True):
            num_checkpoints = self._num_mamba_checkpoints(config)
            if config.max_mamba_cache_size is None:
                # A state takes as much memory as the KV of hundreds of tokens, so all slots get at
                # most the share of SGLang's default --mamba-full-memory-ratio.
                slot_bytes = model.num_gdp_visits * sum(
                    math.prod(shape) * dtypes[stream].itemsize for stream, shape in shapes.items()
                )
                model_memory = free_memory - self._sync_get_memory()[0]
                budget = config.memory_ratio * free_memory - model_memory
                budget *= MAMBA_FULL_MEMORY_RATIO / (1 + MAMBA_FULL_MEMORY_RATIO)
                fitting = int(budget // slot_bytes) - config.max_running_req - 1
                num_checkpoints = max(1, min(num_checkpoints, fitting))
        self.ctx.sconv_state_pool = self.sconv_state_pool = RecurrentStatePool(
            num_layers=model.num_gdp_visits,
            max_running_req=config.max_running_req,
            shapes=shapes,
            dtypes=dtypes,
            device=self.device,
            num_checkpoints=num_checkpoints,
            checkpoint_grid=checkpoint_interval(model.num_householder),
            min_checkpoint_tokens=shapes[GDPStateType.CONV][-1],
        )
        logger.info_rank0(
            f"Gated delta product states: {mem_GB(self.sconv_state_pool.nbytes)}, "
            f"{num_checkpoints} prefix-cache checkpoints"
        )

    def _init_sconv_states(self, config: EngineConfig) -> None:
        disable_radix_cache = getattr(config, "disable_radix_cache", True)
        if not disable_radix_cache and not self.is_hybrid_swa:
            _override(config, "disable_radix_cache", True)
            disable_radix_cache = True
            logger.info_rank0(
                "Disabled the radix cache: for short convolutions it requires hybrid SWA memory."
            )
        self.ctx.sconv_state_pool = self.sconv_state_pool = SconvStatePool(
            num_layers=self.num_kv_layers,
            max_running_req=config.max_running_req,
            kernel_size=self.model.model.sconv_kernel_size,
            dims=self.model.model.sconv_state_dims(),
            dtype=self.dtype,
            device=self.device,
            num_checkpoints=0 if disable_radix_cache else self._num_mamba_checkpoints(config),
        )
        logger.info_rank0(
            f"Short-convolution states: {mem_GB(self.sconv_state_pool.nbytes)}, "
            f"{self.sconv_state_pool.num_checkpoints} prefix-cache checkpoints"
        )

    @staticmethod
    def _num_mamba_checkpoints(config: EngineConfig) -> int:
        """Size the checkpoints for running requests and cached prefixes, as SGLang does."""
        if config.max_mamba_cache_size is not None:
            return config.max_mamba_cache_size
        return MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO * config.max_running_req

    def _init_runtime_buffers(self, config: EngineConfig, free_memory: int) -> None:
        """Allocate model execution state before computing the KV memory budget."""

    def _create_graph_runner(self, **kwargs: Any) -> GraphRunner:
        return GraphRunner(**kwargs)

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        logger.debug_rank0(f"Initializing distributed communication at {config.distributed_addr}")
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _kv_row_bytes(self, config: EngineConfig) -> Tuple[int, int]:
        """The bytes per token of K and V in one layer, and in the BF16 workspace that the layers
        of an MXFP8 pool share."""
        model = config.model_config
        heads = div_even(model.num_kv_heads, config.tp_info.size, allow_replicate=True)
        row_bytes = 2 * heads * model.head_dim * self.dtype.itemsize
        if config.kv_cache_dtype == "mxfp8":
            return MHAKVCacheMXFP8.row_bytes(heads, model.head_dim), row_bytes
        return row_bytes, 0

    def _hybrid_swa_row_bytes(self, row_bytes: int, workspace_row_bytes: int) -> Tuple[int, int]:
        """The bytes per token of the full and the SWA pool, each with its own workspace."""
        full, swa = len(self.full_attention_layer_ids), len(self.swa_attention_layer_ids)
        return (
            full * row_bytes + bool(full) * workspace_row_bytes,
            swa * row_bytes + bool(swa) * workspace_row_bytes,
        )

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:
        new_free_memory = self._sync_get_memory()[0]
        full_depth_layers = self.num_kv_layers
        row_bytes, workspace_row_bytes = self._kv_row_bytes(config)
        cache_per_page = config.page_size * (row_bytes * self.num_kv_layers + workspace_row_bytes)
        if self.is_hybrid_swa:
            # Bytes per full-pool token, with the SWA pool scaled by its ratio, as in SGLang.
            full_row, swa_row = self._hybrid_swa_row_bytes(row_bytes, workspace_row_bytes)
            cache_per_page = int(
                config.page_size * (full_row + config.swa_full_tokens_ratio * swa_row)
            )
        if config.loop_cache_policy == "last_exited":
            assert isinstance(self.model.model, BaseLoopedModel)
            from loopsgl.kvcache.last_exited import LastExitedKVCache

            full_depth_layers += self.model.model.num_core_layers * (
                self.model.model.loop_steps - 1
            )
            cache_per_page = LastExitedKVCache.memory_per_page(
                self.num_kv_layers,
                self.model.model.num_core_layers,
                self.model.model.loop_steps,
                cache_per_page // (2 * self.num_kv_layers),
            )
        if config.max_total_tokens is None:
            model_memory = old_free_memory - new_free_memory
            available_memory = int(config.memory_ratio * old_free_memory) - model_memory
            num_pages = available_memory // cache_per_page - 1  # reserve padding page 0
        elif config.loop_cache_policy == "last_exited":
            # Nominal pages also provide the handles used by tokens that exit early.
            num_pages = div_ceil(config.max_total_tokens * full_depth_layers, self.num_kv_layers)
        else:
            num_pages = config.max_total_tokens // config.page_size

        assert num_pages > 0, "Not enough memory for KV cache, try increasing --memory-ratio"
        if self.is_hybrid_swa:
            return self._solve_swa_pool_sizes(num_pages, config)
        num_tokens = num_pages * config.page_size * self.num_kv_layers // full_depth_layers
        real_kv_size = (num_pages + 1) * cache_per_page
        logger.info(
            f"Allocating {num_tokens} tokens for KV cache (full-depth capacity), "
            f"K + V = {mem_GB(real_kv_size)}"
        )
        return num_pages

    def _solve_swa_pool_sizes(self, num_pages: int, config: EngineConfig) -> int:
        """Size the SWA pool as swa_full_tokens_ratio of the full pool, as SGLang does."""
        page_size = config.page_size
        full_tokens = num_pages * page_size
        swa_tokens = int(full_tokens * config.swa_full_tokens_ratio) // page_size * page_size
        # Prefill charges up to a window plus a page of SWA rows per request, the rows that the
        # prefix cache keeps for the latest state checkpoint, and at least a page for its chunk.
        window = self.sliding_window_size
        if self.sconv_state_pool is not None and self.sconv_state_pool.num_checkpoints:
            window += sconv_track_interval(page_size)
        window = div_ceil(window, page_size) * page_size
        if window + 2 * page_size > swa_tokens:
            raise ValueError(
                f"SWA pool ({swa_tokens} tokens) cannot hold even one request: "
                f"the prefill admission floor is the window ({window}) + "
                f"two pages ({2 * page_size}). "
                f"Increase --swa-full-tokens-ratio or the total KV budget."
            )
        self.num_swa_pages = swa_tokens // page_size
        full_row, swa_row = self._hybrid_swa_row_bytes(*self._kv_row_bytes(config))
        real_kv_size = (full_tokens + page_size) * full_row + (swa_tokens + page_size) * swa_row
        logger.info(
            f"Use sliding window memory pool. full_layer_tokens={full_tokens}, "
            f"swa_layer_tokens={swa_tokens}, K + V = {mem_GB(real_kv_size)}"
        )
        return num_pages

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def forward_batch(self, batch: ForwardBatch, args: BatchSamplingArgs) -> ForwardOutput:
        assert torch.cuda.current_stream() == self.stream
        checkpoints = batch.sconv_checkpoints
        with profile_range("cb.compute.prefill" if batch.is_prefill else "cb.compute.decode"):
            if checkpoints is not None:
                self.sconv_state_pool.copy_slots(checkpoints.restore_src, checkpoints.restore_dst)
            batch.logits_metadata = args.logits_metadata
            logits_output = self.forward(batch)
            next_tokens_gpu, scores = self._sample_with_logprobs(logits_output, args, batch)
            if checkpoints is not None:
                self.sconv_state_pool.copy_slots(checkpoints.decode_src, checkpoints.decode_dst)
            next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
            host_scores = scores.copy_to_cpu() if scores is not None else None
            copy_done_event = torch.cuda.Event()
            copy_done_event.record(self.stream)
            return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event, host_scores)

    def forward(self, batch: ForwardBatch) -> LogitsProcessorOutput:
        """Run the model on a prefill or decode batch, in a CUDA graph if one fits."""
        if self.prefill_graph_runner.bucket_for(batch) is not None:
            return self.prefill_graph_runner.replay(batch, self.attn_backend)
        with self.ctx.forward_batch(batch):
            if self.graph_runner.can_use_cuda_graph(batch):
                return self.graph_runner.replay(batch)
            self.attn_backend.prepare_metadata(batch)
            batch.record_metadata_ready()
            return self.model.forward()

    def _sample_with_logprobs(
        self, logits_output: LogitsProcessorOutput, args: BatchSamplingArgs, batch: ForwardBatch
    ) -> tuple[torch.Tensor, LogitsProcessorOutput | None]:
        """Sample one token per request; score it and forced tokens if the batch asks for it."""
        logits = logits_output.next_token_logits[: batch.size]
        if not args.needs_logprobs_or_trace:
            return self._sample_logits(logits, args, batch), None
        next_tokens = self._sample_with_trace(logits, args, batch)
        # Decode and unscored prompts have no input scores to extend.
        scores = logits_output if logits_output.input_token_logprobs is not None else None
        return next_tokens, self.sampler.compute_logprobs(logits, next_tokens, args, scores)

    def _sample_logits(
        self, logits: torch.Tensor, args: BatchSamplingArgs, batch: ForwardBatch
    ) -> torch.Tensor:
        positions = None
        if args.sampling_seeds is not None:
            # As in SGLang's SamplingPipeline: the position of each row's last token, whose
            # sequence length counts that token in prefill and decode alike.
            positions = batch.seq_lens[: batch.size] - 1
        return self.sampler.sample(logits, args, positions).to(torch.int32)

    def _sample_with_trace(
        self, logits: torch.Tensor, args: BatchSamplingArgs, batch: ForwardBatch
    ) -> torch.Tensor:
        tokens = self._sample_logits(logits, args, batch)
        if args.forced_token_ids is not None:
            tokens = torch.where(args.forced_token_ids >= 0, args.forced_token_ids, tokens)
        return tokens

    def shutdown(self) -> None:
        self.prefill_graph_runner.destroy()
        self.graph_runner.destroy_cuda_graphs()
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _align_up_32(num: int) -> int:
    return (num + 31) // 32 * 32


def _override(config: EngineConfig, attr: str, value: Any) -> None:
    object.__setattr__(config, attr, value)  # this is dangerous, use with caution


def _check_mxfp8_kv_cache(config: EngineConfig) -> None:
    """Accept an MXFP8 KV cache where SGLang does on Hopper: its decode kernel is Inkling 2's."""
    if config.kv_cache_dtype != "mxfp8":
        return
    if torch.cuda.get_device_capability(config.tp_info.rank)[0] != 9:
        raise ValueError("--kv-cache-dtype mxfp8 requires an SM90 (Hopper) GPU.")
    if not config.model_config.has_relative_attention:
        raise ValueError("--kv-cache-dtype mxfp8 supports only Inkling 2 models.")
    if config.loop_cache_policy == "last_exited":
        raise ValueError("--kv-cache-dtype mxfp8 does not support last-exited KV.")
    if config.page_size != MHAKVCacheMXFP8.PAGE_SIZE or config.dtype != torch.bfloat16:
        raise ValueError(
            f"--kv-cache-dtype mxfp8 requires --page-size {MHAKVCacheMXFP8.PAGE_SIZE} and "
            "--dtype bfloat16."
        )


def _adjust_config(config: EngineConfig) -> None:
    override = partial(_override, config)
    backend, page_size = select_attention_backend(config)
    override("attention_backend", backend)
    if page_size != config.page_size:
        override("page_size", page_size)
        logger.info_rank0(f"Auto-selected page size: {page_size}")
    _check_mxfp8_kv_cache(config)
    if config.model_config.has_gdp_state and not getattr(config, "disable_radix_cache", True):
        from loopsgl.kernel.triton.gdp_chunk_prefill import checkpoint_interval

        # Prefixes end at pages, and prefills leave checkpoints of the states on this grid.
        grid = checkpoint_interval(config.model_config.hf_config.linear_num_householder)
        if config.page_size % grid:
            override("page_size", math.lcm(config.page_size, grid))
            logger.info_rank0(f"Page size for the prefix cache: {config.page_size}")

    if config.model_config.is_moe and config.moe_backend == "auto":
        override("moe_backend", "fused")
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")
