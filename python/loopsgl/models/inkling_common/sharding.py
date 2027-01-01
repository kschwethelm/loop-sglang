"""Load one rank's part of a tensor that tensor or expert parallelism splits evenly."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn

from loopsgl.distributed import get_tp_info
from loopsgl.utils import set_weight_attrs


def _load_shard(param: nn.Parameter, loaded_weight: torch.Tensor, *, dim: int) -> None:
    tp = get_tp_info()
    size = param.shape[dim]
    expected = list(param.shape)
    expected[dim] *= tp.size
    if list(loaded_weight.shape) != expected:
        raise ValueError(f"Expected a checkpoint tensor of {expected}, got {loaded_weight.shape}")
    param.data.copy_(loaded_weight.narrow(dim, tp.rank * size, size))


def shard_on_load(param: nn.Parameter, dim: int) -> None:
    """Make the weight loader of ``param`` take this rank's slice along ``dim``."""
    set_weight_attrs(param, {"weight_loader": partial(_load_shard, dim=dim)})
