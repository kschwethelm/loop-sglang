from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from loopsgl.model_executor import EngineConfig

HICACHE_WRITE_POLICIES = ("write_back", "write_through", "write_through_selective")


def _get_pid_suffix() -> str:
    import os
    import uuid

    return f".pid={os.getpid()}.{uuid.uuid4().hex}"


@dataclass(frozen=True)
class CDBConfig:
    refill: bool = True
    min_coda_batch_size: int = 1
    disable_lookahead_exit: bool = False
    cpp_scheduler: Literal["immediate", "lookahead"] | None = None

    def __post_init__(self) -> None:
        if self.cpp_scheduler not in (None, "immediate", "lookahead"):
            raise ValueError("cpp_scheduler must be 'immediate' or 'lookahead'.")
        if self.cpp_scheduler == "lookahead" and self.disable_lookahead_exit:
            raise ValueError("cpp_scheduler='lookahead' requires lookahead exits.")
        if self.cpp_scheduler is not None:
            object.__setattr__(self, "disable_lookahead_exit", self.cpp_scheduler == "immediate")
        if self.min_coda_batch_size < 1:
            raise ValueError("min_coda_batch_size must be positive.")


@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    scheduler: str | None = None
    cdb_config: CDBConfig = field(default_factory=CDBConfig)
    max_prefill_tokens: int = 16384
    chunked_prefill_size: int = 8192
    min_free_slots_delay: int | None = None
    watermark: float = 0.0
    schedule_policy: str = "fcfs"
    admission_policy: str = "new_token_ratio"
    schedule_conservativeness: float = 1.0
    retraction_mode: str = "offload"
    retraction_cpu_memory_gb: float = 16.0
    disable_radix_cache: bool = False
    enable_hierarchical_cache: bool = False
    hicache_ratio: float | None = None
    hicache_size: int = 0
    hicache_write_policy: str = "write_through"
    enable_cuda_event_timing: bool = False
    decode_log_interval: int = 40
    reasoning_parser: str | None = None

    # networking config
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    def __post_init__(self) -> None:
        if self.scheduler is None:
            object.__setattr__(
                self, "scheduler", "cdb" if self.loop_params.exit_threshold is not None else "cb"
            )
        if self.loop_cache_policy is None and self.scheduler == "cdb":
            # Dory 2.0 has no last-exited KV. Its loop count is known before the first loop, so
            # shared KV holds the same loops as in CB.
            policy = "shared" if self.model_config.has_gdp_state else "last_exited"
            object.__setattr__(self, "loop_cache_policy", policy)
        super().__post_init__()
        if self.scheduler not in {"cb", "cdb"}:
            raise ValueError("scheduler must be 'cb' or 'cdb'.")
        if self.scheduler == "cb" and self.loop_params.exit_threshold is not None:
            raise ValueError(
                "Early exit requires scheduler='cdb'; use --scheduler cdb or omit --scheduler."
            )
        if self.scheduler == "cb" and self.cdb_config.cpp_scheduler:
            raise ValueError("The C++ scheduler requires scheduler='cdb'.")
        if self.scheduler == "cdb" and self.loop_cache_policy not in {"shared", "last_exited"}:
            raise ValueError("CDB requires loop_cache_policy='shared' or 'last_exited'.")
        if self.loop_cache_policy == "last_exited" and self.page_size != 1:
            raise ValueError("Last-exited KV requires one-token pages.")
        if self.max_prefill_tokens < 1:
            raise ValueError("max_prefill_tokens must be positive.")
        if isinstance(self.chunked_prefill_size, bool) or not isinstance(
            self.chunked_prefill_size, int
        ):
            raise ValueError("chunked_prefill_size must be an integer.")
        if self.cuda_graph_max_bs_prefill is None:
            object.__setattr__(
                self,
                "cuda_graph_max_bs_prefill",
                self.prefill_chunk_budget or self.max_prefill_tokens,
            )
        if self.max_running_req < 1:
            raise ValueError("max_running_req must be positive.")
        if self.decode_log_interval < 1:
            raise ValueError("decode_log_interval must be positive.")
        if not 0.0 <= self.watermark < 1.0:
            raise ValueError("watermark must be in [0.0, 1.0).")
        if self.admission_policy not in {"new_token_ratio", "greedy"}:
            raise ValueError("admission_policy must be 'new_token_ratio' or 'greedy'.")
        if not isfinite(self.schedule_conservativeness) or self.schedule_conservativeness < 0:
            raise ValueError("schedule_conservativeness must be finite and non-negative.")
        if self.retraction_mode not in {"none", "recompute", "offload"}:
            raise ValueError("retraction_mode must be 'none', 'recompute', or 'offload'.")
        if not isfinite(self.retraction_cpu_memory_gb) or self.retraction_cpu_memory_gb <= 0:
            raise ValueError("retraction_cpu_memory_gb must be finite and positive.")
        if self.enable_hierarchical_cache:
            if self.disable_radix_cache:
                raise ValueError("--enable-hierarchical-cache requires the radix cache.")
            if self.loop_cache_policy == "last_exited":
                raise ValueError("--enable-hierarchical-cache does not support last-exited KV.")
        if self.hicache_ratio is not None and not 0 < self.hicache_ratio < float("inf"):
            raise ValueError("hicache_ratio must be finite and positive.")
        if self.hicache_size < 0:
            raise ValueError("hicache_size must be non-negative.")
        if self.hicache_write_policy not in HICACHE_WRITE_POLICIES:
            raise ValueError(f"hicache_write_policy must be one of {HICACHE_WRITE_POLICIES}.")
        # Only an explicit prompt depth can differ from the decode depth.
        if self.loop_params.prefill_loop_steps is not None:
            prefill, decode = self.model_config.prefill_loop_steps, self.model_config.loop_steps
            if prefill != decode:
                if self.loop_cache_policy == "depth_indexed":
                    raise ValueError(
                        "Unequal prefill/decode depths require shared or last_exited KV."
                    )
                if self.loop_cache_policy == "last_exited" and prefill > decode:
                    raise ValueError("Deeper prefill than decoding requires shared KV.")
                if (
                    not self.disable_radix_cache
                    or self.chunked_prefill_size > 0
                    or self.retraction_mode != "none"
                ):
                    raise ValueError(
                        "Unequal prefill/decode depths require disable_radix_cache=True, "
                        "chunked_prefill_size=-1, and retraction_mode='none'."
                    )
        if self.min_free_slots_delay is not None:
            threshold = min(self.min_free_slots_delay, self.max_running_req)
            object.__setattr__(self, "min_free_slots_delay", threshold if threshold > 1 else None)

    def hybrid_swa_unsupported_reason(self, has_sconv_state: bool = False) -> str | None:
        if self.scheduler == "cdb":
            return "CDB"
        if not self.disable_radix_cache and not has_sconv_state:
            return "the radix cache; pass --disable-radix-cache to enable it"
        return super().hybrid_swa_unsupported_reason(has_sconv_state)

    @property
    def zmq_backend_addr(self) -> str:
        return "ipc:///tmp/loopsgl_0" + self._unique_suffix

    @property
    def zmq_detokenizer_addr(self) -> str:
        return "ipc:///tmp/loopsgl_1" + self._unique_suffix

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        return "ipc:///tmp/loopsgl_2" + self._unique_suffix

    @property
    def prefill_chunk_budget(self) -> int | None:
        size = self.chunked_prefill_size
        return size if size > 0 else None

    @property
    def max_forward_len(self) -> int:
        return self.prefill_chunk_budget or max(self.max_prefill_tokens, self.max_seq_len)

    @property
    def zmq_frontend_addr(self) -> str:
        return "ipc:///tmp/loopsgl_3" + self._unique_suffix
