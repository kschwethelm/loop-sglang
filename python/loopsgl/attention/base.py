from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    import torch

    from loopsgl.core import ForwardBatch


@dataclass
class BaseAttnMetadata(ABC):
    @abstractmethod
    def get_last_indices(self, bs: int) -> torch.Tensor: ...


class BaseAttnBackend(ABC):
    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: ForwardBatch,
        *,
        sliding_window_size: int = -1,
    ) -> torch.Tensor:
        """Attend causally over the cached tokens of each request.

        A non-negative sliding_window_size enables sliding window attention over that many preceding tokens, as in SGLang.
        """
        ...

    def forward_rel_bias(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_bias: torch.Tensor,
        layer_id: int,
        batch: ForwardBatch,
        *,
        sliding_window_size: int = -1,
        decode_epilogue: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Attend as forward does, with a bias on the logits of the nearest tokens.

        rel_bias has shape (tokens, heads, extent); its last dimension is the distance.
        Prefill returns the output in FP32 and the log-sum-exp of each token and head.
        Decode returns decode_epilogue applied to the partials of the split-KV kernel.
        """
        raise ValueError("This attention backend does not support a relative position bias")

    @abstractmethod
    def prepare_metadata(self, batch: ForwardBatch) -> None: ...

    def prepare_core_metadata(self, batch: ForwardBatch, depths: int | torch.Tensor) -> None:
        raise ValueError("This attention backend does not support last-exited KV")

    @abstractmethod
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None: ...

    @abstractmethod
    def prepare_for_capture(self, batch: ForwardBatch) -> None: ...

    @abstractmethod
    def prepare_for_replay(self, batch: ForwardBatch) -> None: ...

    def init_forward_metadata_in_graph(self, batch: ForwardBatch) -> None:
        """Prepare metadata within a decode graph, from the graph's static inputs."""

    def init_full_prefill_graph(self, max_req: int, max_tokens: int, max_seq_len: int) -> None:
        """Allocate the static metadata of prefill graphs that capture attention."""
        raise ValueError("This attention backend does not support full prefill graphs")

    def prepare_full_prefill_metadata(self, batch: ForwardBatch, num_tokens: int) -> None:
        """Refill the metadata of a full prefill graph over num_tokens rows, for capture or replay.

        batch.out_loc holds a location for each row, with padding rows at the padding slot 0.
        """
        raise ValueError("This attention backend does not support full prefill graphs")


class HybridBackend(BaseAttnBackend):
    def __init__(
        self,
        prefill_backend: BaseAttnBackend,
        decode_backend: BaseAttnBackend,
    ) -> None:
        self.prefill_backend = prefill_backend
        self.decode_backend = decode_backend

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: ForwardBatch,
        *,
        sliding_window_size: int = -1,
    ) -> torch.Tensor:
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.forward(q, k, v, layer_id, batch, sliding_window_size=sliding_window_size)

    def prepare_metadata(self, batch: ForwardBatch) -> None:
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.prepare_metadata(batch)

    def prepare_core_metadata(self, batch: ForwardBatch, depths: int | torch.Tensor) -> None:
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        backend.prepare_core_metadata(batch, depths)

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        self.decode_backend.init_capture_graph(max_seq_len, bs_list)

    def prepare_for_capture(self, batch: ForwardBatch) -> None:
        self.decode_backend.prepare_for_capture(batch)

    def prepare_for_replay(self, batch: ForwardBatch) -> None:
        self.decode_backend.prepare_for_replay(batch)

    def init_forward_metadata_in_graph(self, batch: ForwardBatch) -> None:
        self.decode_backend.init_forward_metadata_in_graph(batch)

    def init_full_prefill_graph(self, max_req: int, max_tokens: int, max_seq_len: int) -> None:
        self.prefill_backend.init_full_prefill_graph(max_req, max_tokens, max_seq_len)

    def prepare_full_prefill_metadata(self, batch: ForwardBatch, num_tokens: int) -> None:
        self.prefill_backend.prepare_full_prefill_metadata(batch, num_tokens)
