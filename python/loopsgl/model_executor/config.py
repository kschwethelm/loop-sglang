from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Dict, List, Literal

import torch

from loopsgl.core import LoopParams
from loopsgl.distributed import DistributedInfo
from loopsgl.utils import get_free_port
from loopsgl.utils.hf_transformers import get_config, parse_model_override_args

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from loopsgl.models import ModelConfig


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    attention_backend: str = "auto"
    moe_backend: str = "auto"
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    # None selects full graphs for models with short convolutions, and breakable graphs otherwise.
    cuda_graph_backend_prefill: Literal["full", "breakable", "disabled"] | None = None
    cuda_graph_bs_prefill: List[int] | None = None
    cuda_graph_max_bs_prefill: int | None = None
    page_size: int = 1
    kv_cache_dtype: Literal["auto", "mxfp8"] = "auto"
    memory_ratio: float = 0.9
    distributed_timeout: float = 60.0
    nccl_port: int | None = None
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    max_seq_len_override: int | None = None
    loop_params: LoopParams = field(default_factory=LoopParams)
    json_model_override_args: str = "{}"
    loop_cache_policy: Literal["depth_indexed", "shared", "last_exited"] | None = None
    max_total_tokens: int | None = None
    # SGLang's hybrid SWA memory: sliding-window layers keep their KV in a smaller pool.
    swa_full_tokens_ratio: float = 0.8
    disable_hybrid_swa_memory: bool = False
    # Checkpoints of the recurrent states that the prefix cache can hold.
    max_mamba_cache_size: int | None = None
    mamba_ssm_dtype: Literal["float32", "bfloat16"] = "float32"

    def __post_init__(self) -> None:
        if self.loop_cache_policy is None:
            object.__setattr__(self, "loop_cache_policy", "depth_indexed")
        _ = self.model_override_args
        if self.max_total_tokens is not None and self.max_total_tokens < self.page_size:
            raise ValueError("max_total_tokens must be at least page_size.")
        if not 0 < self.swa_full_tokens_ratio <= 1.0:
            raise ValueError("--swa-full-tokens-ratio should be in range (0, 1.0].")
        if self.max_mamba_cache_size is not None and self.max_mamba_cache_size < 1:
            raise ValueError("max_mamba_cache_size must be positive.")
        if self.kv_cache_dtype not in {"auto", "mxfp8"}:
            raise ValueError("kv_cache_dtype must be 'auto' or 'mxfp8'.")
        if self.mamba_ssm_dtype not in {"float32", "bfloat16"}:
            raise ValueError("mamba_ssm_dtype must be 'float32' or 'bfloat16'.")
        if self.cuda_graph_backend_prefill not in {None, "full", "breakable", "disabled"}:
            raise ValueError(
                "cuda_graph_backend_prefill must be 'full', 'breakable' or 'disabled'."
            )
        if self.cuda_graph_max_bs_prefill is not None and self.cuda_graph_max_bs_prefill < 1:
            raise ValueError("cuda_graph_max_bs_prefill must be positive.")
        if self.cuda_graph_bs_prefill is not None:
            sizes = self.cuda_graph_bs_prefill
            if any(
                isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in sizes
            ):
                raise ValueError("Prefill graph buckets must be positive integers.")
            if len(set(sizes)) != len(sizes):
                raise ValueError("Prefill graph buckets must be unique.")
        port = self.nccl_port
        if port is None:
            port = get_free_port()
        if not 1 <= port <= 65535:
            raise ValueError("nccl_port must be between 1 and 65535.")
        object.__setattr__(self, "nccl_port", port)

    @cached_property
    def model_override_args(self) -> Dict[str, Any]:
        return parse_model_override_args(self.json_model_override_args)

    @cached_property
    def hf_config(self) -> PretrainedConfig:
        return get_config(self.model_path, self.model_override_args)

    @cached_property
    def model_config(self) -> ModelConfig:
        from loopsgl.models import ModelConfig

        return ModelConfig.from_hf(self.hf_config, loop_params=self.loop_params)

    def hybrid_swa_unsupported_reason(self, has_sconv_state: bool = False) -> str | None:
        """Name the setting that keeps sliding-window layers in the full KV pool, if any.

        Only the prefix cache for models with short convolutions supports hybrid SWA memory.
        """
        if self.loop_cache_policy == "last_exited":
            return "last-exited KV"
        return None

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.context_len

    @property
    def max_forward_len(self) -> int:
        return self.max_seq_len

    @property
    def distributed_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.nccl_port}"
