from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import torch

from loopsgl.utils import init_logger

if TYPE_CHECKING:
    from loopsgl.model_executor.config import EngineConfig

logger = init_logger(__name__)


def _unsupported_reason(
    backend: str, config: EngineConfig, capability: tuple[int, int], page_size: int
) -> str | None:
    head_dim = config.model_config.head_dim
    major, minor = capability
    cuda_version = tuple(int(part) for part in (torch.version.cuda or "0.0").split(".")[:2])
    if backend == "fa":
        if major not in (8, 9, 10, 11):
            return "FlashAttention requires a supported SM8x, SM9x, SM10x, or SM11x GPU"
        if head_dim % 8 or not 0 < head_dim <= 256:
            return "FlashAttention requires head dimensions divisible by 8 and at most 256"
        if major == 8 and config.model_config.sliding_window_size >= 0:
            # The SM8x kernels of sgl-fa3 0.1.0.post1 ignore the window offset of the keys, so contexts
            # beyond the window lose their newest tokens (sgl-project/sgl-flash-attn#50).
            return "FlashAttention sliding windows are incorrect on SM8x GPUs"
        if major >= 10 and page_size != 128:
            # FA4 uses TMA for page size 128; other sizes restrict head dimensions.
            return "FA4 paged attention requires a page size of 128"
        if major >= 10 and head_dim > 128:
            return "FA4 requires head dimensions at most 128"
        minimum_cuda = (12, 8) if major >= 10 else (12, 3)
        if cuda_version < minimum_cuda:
            return f"FlashAttention requires CUDA {minimum_cuda[0]}.{minimum_cuda[1]} or newer"
        if config.model_config.has_relative_attention and major != 9:
            return "The relative position bias requires an SM9x GPU"
    elif backend == "fi":
        if major < 8:
            return "FlashInfer requires SM80 or newer for FP16/BF16 attention"
        if head_dim not in (64, 128, 256, 512):
            return "FlashInfer FA2 requires head dimensions of 64, 128, 256, or 512"
    elif backend == "trtllm":
        if major != 10:
            # FlashInfer 0.7.7 auto decode selects TRTLLM-gen only on SM10x.
            return "TRTLLM auto decode requires an SM10x GPU"
        if head_dim not in (64, 128, 256):
            return "TRTLLM requires head dimensions of 64, 128, or 256"
        if page_size not in (16, 32, 64):
            return "TRTLLM requires a page size of 16, 32, or 64"

    try:
        if backend == "fa":
            if major >= 10 or config.model_config.has_relative_attention:
                module = importlib.import_module("sglang.kernels.ops.attention.flash_attention_v4")
                if not module.is_flash_attention_v4_available():
                    return "FA4 is unavailable in the installed sglang"
            else:
                importlib.import_module("sgl_fa3")
        elif backend == "fi":
            module = importlib.import_module("flashinfer")
            if not all(
                hasattr(module, name)
                for name in (
                    "BatchPrefillWithPagedKVCacheWrapper",
                    "BatchDecodeWithPagedKVCacheWrapper",
                )
            ):
                return "FlashInfer paged attention wrappers are unavailable"
        elif backend == "trtllm":
            decode = importlib.import_module("flashinfer.decode")
            prefill = importlib.import_module("flashinfer.prefill")
            if not hasattr(decode, "trtllm_batch_decode_with_kv_cache") or not hasattr(
                prefill, "trtllm_batch_context_with_kv_cache"
            ):
                return "FlashInfer TRTLLM kernels are unavailable"
    except (ImportError, OSError, RuntimeError) as error:
        needs_fa4 = backend == "fa" and (major >= 10 or config.model_config.has_relative_attention)
        hint = "; FA4 needs the `sglang` extra" if needs_fa4 else ""
        return f"backend import failed: {error}{hint}"
    return None


def select_attention_backend(config: EngineConfig) -> tuple[str, int]:
    """Resolve automatic selection and validate explicit prefill/decode backends."""
    from . import validate_attn_backend

    validate_attn_backend(config.attention_backend)
    model = config.model_config
    if config.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Attention backends require FP16 or BF16 model and KV-cache dtype.")
    if config.page_size <= 0:
        raise ValueError("Attention page size must be positive.")
    tp_size = config.tp_info.size
    if (
        model.num_qo_heads % tp_size
        or model.num_qo_heads % model.num_kv_heads
        or (model.num_kv_heads % tp_size and tp_size % model.num_kv_heads)
    ):
        raise ValueError("Query/KV head counts are incompatible with tensor parallelism.")

    capability = torch.cuda.get_device_capability(config.tp_info.rank)
    last_exited = config.loop_cache_policy == "last_exited"
    if last_exited:
        if config.page_size != 1:
            raise ValueError("Last-exited KV requires one-token pages")
        if capability[0] not in (8, 9):
            raise ValueError("Last-exited KV requires the FA3 attention backend")
        if config.attention_backend not in ("auto", "fa"):
            raise ValueError("Last-exited KV requires the FA3 attention backend")
    automatic = config.attention_backend == "auto"
    candidates = (
        ["trtllm", "fa", "fi"]
        if capability[0] == 10
        else (["fa", "fi"] if capability[0] in (9, 11) else ["fi", "fa"])
    )
    if last_exited or model.has_relative_attention:
        candidates = ["fa"]
    if not automatic:
        candidates = [config.attention_backend]
        if model.has_relative_attention and config.attention_backend != "fa":
            raise ValueError("A relative position bias requires the fa attention backend.")

    rejected: list[str] = []
    for candidate in candidates:
        page_size = config.page_size
        if automatic and candidate == "trtllm" and page_size not in (16, 32, 64):
            page_size = 64
        elif (
            automatic
            and (capability[0] >= 10 or model.has_relative_attention)
            and "fa" in candidate.split(",")
        ):
            # FA4, which also computes the relative position bias, uses TMA for this size.
            page_size = 128
        reasons = [
            f"{backend}: {reason}"
            for backend in candidate.split(",")
            if (reason := _unsupported_reason(backend, config, capability, page_size))
        ]
        if not reasons:
            mode = "Auto-selected" if automatic else "Selected"
            logger.info_rank0(
                f"{mode} attention backend: {candidate} "
                f"(SM{capability[0]}{capability[1]}, head_dim={model.head_dim}, "
                f"dtype={config.dtype}, page_size={page_size})"
            )
            return candidate, page_size
        rejected.extend(reasons)
        if automatic:
            logger.info_rank0(f"Skipping attention backend {candidate}: {'; '.join(reasons)}")

    hint = ""
    if last_exited and capability[0] == 8 and model.sliding_window_size >= 0:
        hint = (
            " (for CDB on SM8x with this model, use --loop-cache-policy shared with the fi backend)"
        )
    raise ValueError(f"No compatible attention backend: {'; '.join(rejected)}{hint}")
