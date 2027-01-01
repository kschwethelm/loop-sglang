# Adapted from SGLang v1.0.1: python/sglang/srt/models/inkling_common/inkling2_attn_res.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Queries are always scaled ahead of time, by Inkling2AttnRes.scale_queries after loading.
# Removed features: row windows of the expert parallel path, and ROCm.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
from torch import nn


def block_attn_res(
    blocks: list[torch.Tensor],
    partial_block: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    scaled_queries: torch.Tensor,
    *,
    normalize_values: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Attend over the finished residual blocks and the partial one, once per query row."""
    partial_addend = None
    if isinstance(partial_block, tuple):
        partial_block, partial_addend = partial_block
    sources = [*blocks, partial_block]
    return attn_res(
        [x.contiguous() for x in sources],
        partial_addend.contiguous() if partial_addend is not None else None,
        scaled_queries.view(-1, scaled_queries.shape[-1]),
        normalize_values=normalize_values,
    )


class Inkling2AttnRes(nn.Module):
    """Learned queries that pick each layer's input from the residual blocks before it."""

    def __init__(
        self,
        n_layers: int,
        hidden_dim: int,
        n_layers_per_attn_res_block: int,
        local_layer_ids: list[int],
        normalize_values: bool = False,
    ) -> None:
        super().__init__()
        assert 0 < n_layers_per_attn_res_block <= n_layers
        self.n_layers_per_attn_res_block = n_layers_per_attn_res_block
        self.local_layer_ids = frozenset(local_layer_ids)
        self.normalize_values = normalize_values

        def query(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.zeros(shape, dtype=torch.float32), requires_grad=False)

        # Global layers read their Q, K and V inputs with separate queries.
        self.attn_queries = nn.ParameterList(
            [
                query(hidden_dim) if i in self.local_layer_ids else query(3, hidden_dim)
                for i in range(1, n_layers)
            ]
        )
        self.mlp_queries = nn.ParameterList([query(hidden_dim) for _ in range(n_layers)])
        self.output_query = query(hidden_dim)
        self._scaled_queries: list[torch.Tensor] = []

    def scale_queries(self) -> None:
        """Cache queries * hidden**-0.5."""
        queries = [*self.attn_queries, *self.mlp_queries, self.output_query]
        self._scaled_queries = [q.data * (q.shape[-1] ** -0.5) for q in queries]

    def scaled_attn_query(self, layer_idx: int) -> torch.Tensor:
        assert layer_idx > 0
        return self._scaled_queries[layer_idx - 1]

    def scaled_mlp_query(self, layer_idx: int) -> torch.Tensor:
        return self._scaled_queries[len(self.attn_queries) + layer_idx]

    def is_block_boundary(self, layer_idx: int) -> bool:
        return layer_idx % self.n_layers_per_attn_res_block == 0

    def compute_output(self, blocks: list[torch.Tensor], partial: torch.Tensor) -> torch.Tensor:
        return block_attn_res(
            blocks, partial, self._scaled_queries[-1], normalize_values=self.normalize_values
        )[0]


@dataclass
class Inkling2AttnResState:
    attn_res: Inkling2AttnRes
    partial: torch.Tensor
    blocks: list[torch.Tensor] = field(default_factory=list)

    def attention_input(self, layer_idx: int) -> tuple[torch.Tensor, ...]:
        """One input stream for a local layer, and separate Q, K and V streams for a global one."""
        if not self.blocks:
            return (self.partial,) * (1 if layer_idx in self.attn_res.local_layer_ids else 3)
        return block_attn_res(
            self.blocks,
            self.partial,
            self.attn_res.scaled_attn_query(layer_idx),
            normalize_values=self.attn_res.normalize_values,
        )

    def mlp_input(self, layer_idx: int, attn_output: torch.Tensor) -> torch.Tensor:
        partial: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
        if self.attn_res.is_block_boundary(layer_idx):
            blocks, partial = [*self.blocks, self.partial], attn_output
        else:
            blocks, partial = self.blocks, (self.partial, attn_output)
        return block_attn_res(
            blocks,
            partial,
            self.attn_res.scaled_mlp_query(layer_idx),
            normalize_values=self.attn_res.normalize_values,
        )[0]

    def finalize_layer(
        self, layer_idx: int, attn_output: torch.Tensor, mlp_output: torch.Tensor
    ) -> None:
        if self.attn_res.is_block_boundary(layer_idx):
            self.blocks.append(self.partial)
            self.partial = attn_output + mlp_output
        else:
            self.partial = residual_add(self.partial, attn_output, mlp_output)

    def finalize_layer_with(
        self, layer_idx: int, update: Callable[[torch.Tensor | None], torch.Tensor]
    ) -> None:
        """Like finalize_layer, with update(partial or None) computing
        partial + attention + mlp (or attention + mlp at a block boundary)."""
        if self.attn_res.is_block_boundary(layer_idx):
            self.blocks.append(self.partial)
            self.partial = update(None)
        else:
            self.partial = update(self.partial)

    def compute_output(self) -> torch.Tensor:
        return self.attn_res.compute_output(self.blocks, self.partial)
