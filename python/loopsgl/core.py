from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, List, Literal, Tuple

import torch

from loopsgl.utils.token_sequence_matcher import TokenSequenceMatcher

if TYPE_CHECKING:
    from loopsgl.attention import BaseAttnBackend, BaseAttnMetadata
    from loopsgl.attention.gdp_backend import GDPMetadata
    from loopsgl.attention.inkling_sconv_backend import InklingShortConvMetadata
    from loopsgl.kvcache import BaseCacheHandle, BaseKVCachePool
    from loopsgl.kvcache.base import RetractionBackup
    from loopsgl.kvcache.sconv_pool import RecurrentStatePool, SconvCheckpoints
    from loopsgl.layers.logits_processor import LogitsMetadata
    from loopsgl.moe import BaseMoeBackend
    from loopsgl.stopping import StopChecker


@dataclass(frozen=True)
class LoopParams:
    loop_steps: int | None = None
    prefill_loop_steps: int | None = None
    exit_threshold: float | None = None

    def __post_init__(self) -> None:
        for name in ("loop_steps", "prefill_loop_steps"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")


# A temperature below this samples greedily, as SGLang's _SAMPLING_EPS.
_SAMPLING_EPS = 1e-6

# 2**64 / golden ratio: a request's samples get seeds far from each other and from
# the small seeds clients pick by hand.
_SAMPLE_SEED_STRIDE = 0x9E3779B97F4A7C15


@dataclass
class SamplingParams:
    # 0 samples greedily: normalize turns it into a top_k of 1, as SGLang does.
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    # SGLang's default; None generates up to the context length, 0 only runs the prefill.
    max_new_tokens: int | None = 128
    stop: str | List[str] | None = None
    no_stop_trim: bool = False
    skip_special_tokens: bool = False
    sampling_seed: int | None = None
    # Loops of this request, for models that take a loop count per request; None runs the server's.
    num_loops: int | None = None
    replay_exit_depths: List[int] | None = None  # predetermined exit depths for reproducibility
    return_loop_steps: bool = False
    trace_decode_token_ids: List[int] | None = None

    def __post_init__(self) -> None:
        self.normalize()

    def normalize(self) -> None:
        """Normalize stop strings to the representation used by the scheduler, and a near-zero
        temperature to greedy sampling."""
        from loopsgl.stopping import normalize_stops

        self.stop = normalize_stops(self.stop)
        # Adapted from SGLang main (commit 833eee7): SamplingParams.normalize in
        # python/sglang/srt/sampling/sampling_params.py.
        # Global context: verify rejects a temperature that is not a number.
        if (
            isinstance(self.temperature, (int, float))
            and not isinstance(self.temperature, bool)
            and 0 <= self.temperature < _SAMPLING_EPS
        ):
            # top_k = 1 means greedy sampling
            self.temperature = 1.0
            self.top_k = 1

    def verify(self) -> None:
        """Reject unsupported sampling values before dispatching model work."""
        trace = self.trace_decode_token_ids
        if trace is not None:
            if not isinstance(trace, list) or not trace:
                raise ValueError("trace_decode_token_ids must be a nonempty list of token IDs.")
            if len(trace) != self.max_new_tokens:
                raise ValueError("Forced-token trace must match max_new_tokens exactly.")
            if not self.ignore_eos or self.stop:
                raise ValueError("Forced decoding requires ignore_eos=True and no string stops.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be a nonnegative finite number.")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not isfinite(self.top_p)
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be in (0, 1].")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or (self.top_k != -1 and self.top_k < 1)
        ):
            raise ValueError("top_k must be -1 (disable) or a positive integer.")
        if self.max_new_tokens is not None:
            if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int):
                raise ValueError("max_new_tokens must be an integer or None.")
            if self.max_new_tokens < 0:
                raise ValueError(f"max_new_tokens must be at least 0, got {self.max_new_tokens}.")
        # Adapted from SGLang main (commit 833eee7): SamplingParams.verify in
        # python/sglang/srt/sampling/sampling_params.py.
        if self.sampling_seed is not None:
            if isinstance(self.sampling_seed, bool) or not isinstance(self.sampling_seed, int):
                raise ValueError(
                    f"sampling_seed must be an integer, got {type(self.sampling_seed).__name__}."
                )
            if not -(2**63) <= self.sampling_seed <= 2**63 - 1:
                raise ValueError(
                    f"sampling_seed must be in [-2**63, 2**63 - 1], got {self.sampling_seed}."
                )

    # Adapted from SGLang main (commit 833eee7): python/sglang/srt/sampling/sampling_params.py.
    # Global context: loopsgl rejects n > 1, so every request is its sample 0.
    def for_sample(self, sample_index: int) -> SamplingParams:
        """These params for sample `sample_index` of the request's n samples.

        Sample 0 keeps the request's seed, so n=1 is unchanged; the others get seeds
        of their own, or n samples sharing a seed and prompt would be n copies.
        """
        if self.sampling_seed is None or sample_index == 0:
            return self
        seed = (self.sampling_seed + sample_index * _SAMPLE_SEED_STRIDE) % (1 << 64)
        if seed >= 1 << 63:
            seed -= 1 << 64
        params = copy.copy(self)
        params.sampling_seed = seed
        return params

    @property
    def is_greedy(self) -> bool:
        """A top_k of 1 samples the argmax, whatever top_p is, as SGLang's all_greedy."""
        return self.top_k == 1


@dataclass(eq=False)
class ReqKvInfo:
    """KV ownership independent of the request's token history and sampling state."""

    req_pool_idx: int | None = None
    kv_committed_len: int = 0
    kv_allocated_len: int = 0
    reclaimed_versions: int = 0  # only for last-exited KV cache policy
    cache_handle: BaseCacheHandle | None = None
    retraction_backup: RetractionBackup | None = None
    # Rows below this position have released their sliding-window KV, or belong to the prefix
    # cache (hybrid SWA pools only).
    swa_evicted_seqlen: int = 0
    # Checkpoints of the short-convolution states that are not in the prefix cache yet, in order:
    # the tokens before each, and its slot.
    sconv_checkpoints: List[Tuple[int, int]] = field(default_factory=list)
    # The checkpoint of the matched prefix, which the first prefill copies.
    sconv_restore_slot: int | None = None

    @property
    def holds_kv(self) -> bool:
        return self.req_pool_idx is not None

    def reset_device_state(self) -> None:
        """Clear released GPU ownership while retaining a CPU retraction backup."""
        self.req_pool_idx = None
        self.kv_committed_len = 0
        self.kv_allocated_len = 0
        self.reclaimed_versions = 0  # only for last-exited KV cache policy
        self.cache_handle = None
        self.swa_evicted_seqlen = 0
        assert not self.sconv_checkpoints, "Release the state checkpoints first."
        self.sconv_restore_slot = None


@dataclass(eq=False)
class Req:
    """Persistent input, output, and execution state across the request lifecycle."""

    uid: int
    origin_input_ids: torch.Tensor  # cpu tensor
    sampling_params: SamplingParams
    output_ids: List[int] = field(default_factory=list)
    kv: ReqKvInfo = field(default_factory=ReqKvInfo)
    return_logprob: bool = False
    logprob_start_len: int = -1
    top_logprobs_num: int = 0
    # Seed this row samples with in a seeded batch when it has no sampling_seed.
    filler_seed: int | None = None
    require_reasoning: bool = False
    fill_ids: torch.Tensor = field(init=False)
    device_len: int = field(default=0, init=False)
    inflight_middle_chunks: int = field(default=0, init=False)
    finished_reason: Literal["length", "eos", "stop", "abort"] | None = field(
        default=None, init=False
    )
    stop_checker: StopChecker | None = field(default=None, init=False)
    is_retracted: bool = field(default=False, init=False)
    retraction_count: int = field(default=0, init=False)
    # The retraction_count of the last RequestOutputStats sent; None before any.
    request_stats_retraction_count: int | None = field(default=None, init=False)
    # Prompt tokens served from the prefix cache at the first admission.
    cached_tokens: int = field(default=0, init=False)
    # Subset of cached_tokens loaded back from host memory under --enable-hierarchical-cache.
    host_cached_tokens: int = field(default=0, init=False)
    # Output tokens up to and including the end of the reasoning.
    reasoning_tokens: int = field(default=0, init=False)
    # Whether the reasoning phase has finished (only meaningful with require_reasoning).
    _is_reasoning_over: bool = field(default=False, init=False)
    _think_end_matcher: TokenSequenceMatcher | None = field(default=None, init=False)
    _think_end_match_len: int = field(default=0, init=False)
    # Extend and decode batches this request joined since admission, as in SGLang.
    extend_batch_idx: int = field(default=0, init=False)
    decode_batch_idx: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        assert self.origin_input_ids.is_cpu and self.origin_input_ids.ndim == 1
        assert len(self.origin_input_ids) > 0
        self.prepare_for_prefill()

    @property
    def origin_input_len(self) -> int:
        return len(self.origin_input_ids)

    @property
    def extra_key(self) -> int | None:
        """Requests with different keys never share a cached prefix, as in SGLang.

        The recurrent states and KV of a model with a loop count per request depend on it.
        """
        return self.sampling_params.num_loops

    @property
    def input_len(self) -> int:
        """Length of the current prefill or recomputation history."""
        return len(self.fill_ids)

    @property
    def total_len(self) -> int:
        return self.origin_input_len + len(self.output_ids)

    @property
    def max_device_len(self) -> int:
        return self.origin_input_len + self.sampling_params.max_new_tokens

    @property
    def output_len(self) -> int:
        return self.max_device_len - self.input_len

    @property
    def num_generated_tokens(self) -> int:
        return len(self.output_ids)

    def get_token_ids(self) -> torch.Tensor:
        """Materialize history only for prefill, prefix insertion, or CPU restore."""
        if not self.output_ids:
            return self.origin_input_ids
        return torch.cat(
            [
                self.origin_input_ids,
                torch.tensor(self.output_ids, dtype=self.origin_input_ids.dtype),
            ]
        )

    def prepare_for_prefill(self) -> None:
        assert not self.kv.holds_kv and self.inflight_middle_chunks == 0
        self.fill_ids = self.get_token_ids()
        self.device_len = 0

    def finished(self) -> bool:
        return self.finished_reason is not None

    # Adapted from SGLang main (commit 833eee7): python/sglang/srt/managers/req.py.
    # Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
    def take_request_stats_due(self) -> bool:
        """Whether this output row carries the request's stats, recording the
        send: due on the first output, the first after each retraction, and the
        finished row."""
        if self.request_stats_retraction_count != self.retraction_count or self.finished():
            self.request_stats_retraction_count = self.retraction_count
            return True
        return False

    # Adapted from SGLang main (commit 833eee7): python/sglang/srt/managers/req.py.
    # Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
    # Removed features: the lookahead token of detectors that are not ported.
    def update_reasoning_tokens(self, token_id: int | List[int], think_end_ids: List[int]) -> None:
        if self._is_reasoning_over:
            return

        if not isinstance(token_id, list):
            token_id = [token_id]

        if self._think_end_matcher is None:
            self._think_end_matcher = TokenSequenceMatcher(think_end_ids)

        matched = self._think_end_match_len
        for position, token in enumerate(token_id):
            matched = self._think_end_matcher.advance(matched, token)
            if matched == len(self._think_end_matcher):
                self.reasoning_tokens += position + 1
                self._is_reasoning_over = True
                return

        self._think_end_match_len = matched
        self.reasoning_tokens += len(token_id)

    def reset_for_retract(self) -> None:
        """Retain token history and output limits while dropping released GPU state."""
        assert self.device_len == self.total_len, "Drain outstanding results before retraction."
        assert self.inflight_middle_chunks == 0
        self.retraction_count += 1
        self.is_retracted = True
        self.extend_batch_idx = 0
        self.decode_batch_idx = 0
        self.kv.reset_device_state()

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.kv.kv_committed_len

    def complete_one(self, *, is_middle_chunk: bool) -> None:
        self.kv.kv_committed_len = self.device_len
        if not is_middle_chunk:
            self.device_len += 1

    def append_host(self, next_token: int) -> None:
        self.output_ids.append(next_token)

    @property
    def can_decode(self) -> bool:
        return not self.finished() and self.device_len >= self.input_len and self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self)}(uid={self.uid}, req_pool_idx={self.kv.req_pool_idx}, "
            f"kv_committed_len={self.kv.kv_committed_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


@dataclass
class ForwardBatch:
    """Execution snapshot independent of mutable scheduler request membership."""

    size: int
    phase: Literal["prefill", "decode"]
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    extend_lens: torch.Tensor
    seq_lens_cpu: Tuple[int, ...]
    extend_lens_cpu: Tuple[int, ...]
    # The loop count of each request, for models that take one per request.
    loop_counts: torch.Tensor | None = None
    loop_counts_cpu: Tuple[int, ...] | None = None
    input_ids: torch.Tensor = field(init=False)
    positions: torch.Tensor = field(init=False)
    out_loc: torch.Tensor = field(init=False)
    attn_metadata: BaseAttnMetadata = field(init=False)
    sconv_metadata: InklingShortConvMetadata = field(init=False)
    gdp_metadata: GDPMetadata = field(init=False)
    # Copies between requests and checkpoints of the prefix cache, for models with short
    # convolutions.
    sconv_checkpoints: SconvCheckpoints | None = field(default=None, init=False)
    logits_metadata: LogitsMetadata | None = field(default=None, init=False)
    # The buffer that decode graphs write their FP32 logits to
    next_token_logits_buffer: torch.Tensor | None = field(default=None, init=False)
    # Return logits in the LM head's dtype, for consumers that only take their argmax
    logits_in_lm_head_dtype: bool = field(default=False, init=False)
    metadata_ready: torch.cuda.Event | None = field(default=None, init=False)
    prefill_num_tokens: int | None = field(
        default=None, init=False
    )  # For attention breaks in prefill graphs

    def record_metadata_ready(self) -> None:
        """Fence page-table reads before the scheduler can remap cached prefixes."""
        self.metadata_ready = torch.cuda.Event()
        self.metadata_ready.record()

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def padded_size(self) -> int:
        return len(self.seq_lens_cpu)

    @property
    def num_loops(self) -> int | None:
        """The largest loop count of the requests, which the whole batch runs."""
        return None if self.loop_counts_cpu is None else max(self.loop_counts_cpu)


@dataclass
class Context:
    page_size: int
    # NOTE: this table always treat page_size = 1
    page_table: torch.Tensor = field(init=False)
    attn_backend: BaseAttnBackend = field(init=False)
    moe_backend: BaseMoeBackend = field(init=False)
    kv_cache: BaseKVCachePool = field(init=False)
    # Only for models with short convolutions or gated delta products.
    sconv_state_pool: RecurrentStatePool = field(init=False)
    _batch: ForwardBatch | None = field(default=None, init=False)

    @property
    def batch(self) -> ForwardBatch:
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: ForwardBatch):
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch
            yield
        finally:
            self._batch = None


_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX
