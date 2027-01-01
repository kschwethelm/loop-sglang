from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    from loopsgl.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
    from loopsgl.layers.vocab_parallel_embedding import ParallelLMHead


class BaseLLMModel(ABC, nn.Module):
    model: nn.Module
    lm_head: ParallelLMHead
    # The largest loop count of a request, for models that take one per request.
    max_request_loops: int | None = None
    logits_processor: LogitsProcessor

    @abstractmethod
    def forward(self) -> LogitsProcessorOutput: ...
