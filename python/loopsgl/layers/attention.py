from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from loopsgl.core import get_global_ctx
from loopsgl.distributed import get_tp_info
from loopsgl.utils import div_even
from loopsgl.utils.breakable_graph import eager_on_graph, is_prefill_graph_warmup


@eager_on_graph()
def _prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    layer_id: int,
    core_metadata_depth: int | torch.Tensor | None = None,
    sliding_window_size: int = -1,
) -> None:
    """Write attention over real query rows into a stable token-bucket output.

    The first core layer also prepares last-exited KV addresses for its depth.
    """
    if is_prefill_graph_warmup():
        out.zero_()
        return
    ctx = get_global_ctx()
    batch = ctx.batch
    count = batch.prefill_num_tokens
    assert count is not None
    if core_metadata_depth is not None:
        ctx.attn_backend.prepare_core_metadata(batch, core_metadata_depth)
    result = ctx.attn_backend.forward(
        q[:count], k[:count], v[:count], layer_id, batch, sliding_window_size=sliding_window_size
    )
    out[:count].copy_(result)
    out[count:].zero_()


@eager_on_graph()
def _prefill_rel_bias_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    layer_id: int,
    sliding_window_size: int = -1,
) -> None:
    """_prefill_attention with a relative position bias, which also returns the log-sum-exp."""
    if is_prefill_graph_warmup():
        out.zero_()
        lse.zero_()
        return
    ctx = get_global_ctx()
    batch = ctx.batch
    count = batch.prefill_num_tokens
    assert count is not None
    result, result_lse = ctx.attn_backend.forward_rel_bias(
        q[:count],
        k[:count],
        v[:count],
        rel_bias[:count],
        layer_id,
        batch,
        sliding_window_size=sliding_window_size,
    )
    out[:count].copy_(result)
    out[count:].zero_()
    lse[:count].copy_(result_lse)
    lse[count:].zero_()


class AttentionLayer(nn.Module):
    """Store K/V and attend over the cache, as SGLang's RadixAttention.

    The model should apply any query/key normalization and rotary embedding before calling it.
    Head counts are global; the layer divides them by the tensor-parallel size, where SGLang's
    RadixAttention takes per-rank counts.
    """

    def __init__(
        self,
        layer_id: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window_size: int = -1,
    ) -> None:
        super().__init__()
        assert num_qo_heads % num_kv_heads == 0
        self.layer_id = layer_id
        self.head_dim = head_dim
        tp_size = get_tp_info().size
        self.num_qo_heads = div_even(num_qo_heads, tp_size)
        self.num_kv_heads = div_even(num_kv_heads, tp_size, allow_replicate=True)
        self.qo_attn_dim = self.num_qo_heads * head_dim
        self.kv_attn_dim = self.num_kv_heads * head_dim
        self.sliding_window_size = sliding_window_size

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cache_layer_id: int | None = None,
        core_metadata_depth: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend with one row per token and all local heads flattened in each row."""
        ctx = get_global_ctx()
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        layer_id = self.layer_id if cache_layer_id is None else cache_layer_id
        if ctx.batch.prefill_num_tokens is not None:
            o = torch.empty_like(q)
            _prefill_attention(q, k, v, o, layer_id, core_metadata_depth, self.sliding_window_size)
        else:
            if core_metadata_depth is not None:
                ctx.attn_backend.prepare_core_metadata(ctx.batch, core_metadata_depth)
            o = ctx.attn_backend.forward(
                q, k, v, layer_id, ctx.batch, sliding_window_size=self.sliding_window_size
            )
        return o.view(-1, self.qo_attn_dim)

    def forward_rel_bias(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_bias: torch.Tensor,
        *,
        cache_layer_id: int | None = None,
        decode_epilogue: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Attend with a relative position bias; see BaseAttnBackend.forward_rel_bias."""
        ctx = get_global_ctx()
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        layer_id = self.layer_id if cache_layer_id is None else cache_layer_id
        if ctx.batch.prefill_num_tokens is not None:
            o = torch.empty_like(q, dtype=torch.float32)
            lse = q.new_empty(q.shape[:2], dtype=torch.float32)
            _prefill_rel_bias_attention(
                q, k, v, rel_bias, o, lse, layer_id, self.sliding_window_size
            )
            return o, lse
        return ctx.attn_backend.forward_rel_bias(
            q,
            k,
            v,
            rel_bias,
            layer_id,
            ctx.batch,
            sliding_window_size=self.sliding_window_size,
            decode_epilogue=decode_epilogue,
        )
