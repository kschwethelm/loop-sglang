from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

    from loopsgl.models import ModelConfig

    from .allocator import BaseTokenToKVPoolAllocator, SWATokenToKVPoolAllocator
    from .sconv_pool import SconvStatePool

from .base import (
    BaseCacheHandle,
    BaseKVCachePool,
    BasePrefixCache,
    MatchResult,
    SizeInfo,
)


def create_kvcache_pool(
    model_config: ModelConfig,
    num_kv_layers: int,
    num_pages: int,
    page_size: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    core_start: int | None = None,
    core_end: int | None = None,
    loop_steps: int | None = None,
    swa_attention_layer_ids: list[int] | None = None,
    full_attention_layer_ids: list[int] | None = None,
    num_swa_pages: int | None = None,
    kv_cache_dtype: Literal["auto", "mxfp8"] = "auto",
) -> BaseKVCachePool:
    from .mha_pool import MHAKVCache, MHAKVCacheMXFP8  # TODO: support MLA

    pool_class = MHAKVCacheMXFP8 if kv_cache_dtype == "mxfp8" else MHAKVCache
    if swa_attention_layer_ids is not None:
        from .swa_memory_pool import SWAKVPool

        assert full_attention_layer_ids is not None and num_swa_pages is not None
        assert core_start is None, "Hybrid SWA memory does not support last-exited KV."
        # num_pages and num_swa_pages include the padding page 0 of each sub-pool.
        return SWAKVPool(
            size=(num_pages - 1) * page_size,
            size_swa=(num_swa_pages - 1) * page_size,
            page_size=page_size,
            dtype=dtype,
            head_num=model_config.num_kv_heads,
            head_dim=model_config.head_dim,
            swa_attention_layer_ids=swa_attention_layer_ids,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            pool_class=pool_class,
        )
    if core_start is not None:
        from .last_exited import LastExitedKVCache

        assert core_end is not None and loop_steps is not None
        assert kv_cache_dtype == "auto", "Last-exited KV does not support MXFP8."
        return LastExitedKVCache(
            num_kv_heads=model_config.num_kv_heads,
            num_pages=num_pages,
            page_size=page_size,
            num_layers=num_kv_layers,
            head_dim=model_config.head_dim,
            device=device,
            dtype=dtype,
            core_start=core_start,
            core_end=core_end,
            loop_steps=loop_steps,
        )
    return pool_class(
        num_kv_heads=model_config.num_kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        num_layers=num_kv_layers,
        head_dim=model_config.head_dim,
        device=device,
        dtype=dtype,
    )


def create_token_to_kv_pool_allocator(
    size: int,
    page_size: int,
    device: torch.device,
    kv_cache: BaseKVCachePool | None = None,
) -> BaseTokenToKVPoolAllocator:
    """Create the allocator of a pool, as SGLang's ModelRunner does in init_memory_pool."""
    import torch

    from .allocator import (
        PagedTokenToKVPoolAllocator,
        SWATokenToKVPoolAllocator,
        TokenToKVPoolAllocator,
    )
    from .swa_memory_pool import SWAKVPool

    dtype = kv_cache.dtype if kv_cache is not None else torch.bfloat16
    if isinstance(kv_cache, SWAKVPool):
        assert size == kv_cache.size
        return SWATokenToKVPoolAllocator(
            size, kv_cache.size_swa, page_size, dtype, device, kv_cache
        )
    if page_size == 1:
        return TokenToKVPoolAllocator(size, dtype, device, kv_cache)
    return PagedTokenToKVPoolAllocator(size, page_size, dtype, device, kv_cache)


def create_prefix_cache(
    device: torch.device,
    disable_radix_cache: bool = False,
    *,
    swa_allocator: SWATokenToKVPoolAllocator | None = None,
    sconv_state_pool: SconvStatePool | None = None,
    sliding_window_size: int = -1,
) -> BasePrefixCache:
    """Create the radix cache, its hybrid variant, or its no-prefix-reuse implementation."""
    if disable_radix_cache:
        from .no_prefix_cache import NoPrefixCache

        return NoPrefixCache(device=device)
    if swa_allocator is not None:
        from .hybrid_radix_cache import HybridRadixCache

        if sliding_window_size < 1 or sconv_state_pool is None:
            raise ValueError(
                "With hybrid SWA memory, the radix cache requires a sliding window and "
                "short-convolution states."
            )
        return HybridRadixCache(device, swa_allocator, sconv_state_pool, sliding_window_size)
    from .radix_cache import RadixPrefixCache

    return RadixPrefixCache(device=device)


__all__ = [
    "create_kvcache_pool",
    "create_prefix_cache",
    "create_token_to_kv_pool_allocator",
    "BaseKVCachePool",
    "BaseCacheHandle",
    "BasePrefixCache",
    "SizeInfo",
    "MatchResult",
]
