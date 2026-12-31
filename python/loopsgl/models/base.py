from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    import torch

    from loopsgl.layers.vocab_parallel_embedding import ParallelLMHead


class BaseLLMModel(ABC, nn.Module):
    model: nn.Module
    lm_head: ParallelLMHead

    @abstractmethod
    def forward(self) -> torch.Tensor: ...
