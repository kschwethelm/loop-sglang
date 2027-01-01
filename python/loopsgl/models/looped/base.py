from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Iterable, Literal, Set, Tuple

from loopsgl.core import LoopParams, get_global_ctx
from loopsgl.distributed import try_get_tp_info
from loopsgl.layers.logits_processor import LogitsProcessorOutput
from loopsgl.model_loader.weight_utils import default_weight_loader
from loopsgl.utils import init_logger
from torch import nn

from ..base import BaseLLMModel

if TYPE_CHECKING:
    import torch


logger = init_logger(__name__)


class BaseLoopedModel(ABC, nn.Module):
    # Stateless preludes are deterministic and row-local, with no persistent request-state access.
    prelude_is_stateless: bool = False

    def __init__(
        self,
        *,
        loop_steps: int,
        num_core_layers: int,
        num_prelude_layers: int = 0,
        num_coda_layers: int = 0,
        prefill_loop_steps: int | None = None,
        exit_threshold: float | None = None,
    ) -> None:
        super().__init__()
        if loop_steps is None:
            raise ValueError("loop_steps must be a positive integer")
        self.loop_params = LoopParams(
            loop_steps=loop_steps,
            prefill_loop_steps=prefill_loop_steps,
            exit_threshold=exit_threshold,
        )
        self.num_prelude_layers = num_prelude_layers
        self.num_core_layers = num_core_layers
        self.num_coda_layers = num_coda_layers
        self._loop_cache_policy: Literal["depth_indexed", "shared", "last_exited"] = "depth_indexed"

    @property
    def loop_steps(self) -> int:
        assert self.loop_params.loop_steps is not None
        return self.loop_params.loop_steps

    @property
    def prefill_loop_steps(self) -> int:
        steps = self.loop_params.prefill_loop_steps
        return self.loop_steps if steps is None else steps

    @property
    def loop_cache_policy(self) -> Literal["depth_indexed", "shared", "last_exited"]:
        return self._loop_cache_policy

    @loop_cache_policy.setter
    def loop_cache_policy(self, policy: Literal["depth_indexed", "shared", "last_exited"]) -> None:
        if policy == "shared" and policy != self._loop_cache_policy and self.loop_steps > 1:
            tp_info = try_get_tp_info()
            if tp_info is None or tp_info.is_primary():
                logger.warning(
                    "Shared KV cache leads to different attention patterns during prefill and decode. "
                    "Prefill tokens attends to the same loop step, while decode tokens attend to the last processed loop step. "
                    "Retraction with recomputation and prefix reuse may change cached KV and subsequent outputs."
                )
        self._loop_cache_policy = policy

    @property
    def num_kv_layers(self) -> int:
        """Count the number of KV cache slot indices needed by the model.

        Prelude and coda run once, so each attention layer needs one cache slot.
        Core layers might need multiple cache slots depending on which cache policy is used:
        - Depth-indexed gives each loop step its own cache slot, using the existing cache layout.
        - Shared KV gives only one KV slot that is shared (and overwritten) across loop steps.
        - Last-exited KV gives each loop step its own cache slot, but uses a different implementation method
          that does not rely on slot indices. So we count one slot.
        """
        slots = self.loop_steps if self.loop_cache_policy == "depth_indexed" else 1
        return self.num_prelude_layers + slots * self.num_core_layers + self.num_coda_layers

    def prelude_cache_layer_index(self, layer_id: int) -> int:
        return layer_id

    def core_cache_layer_index(self, layer_id: int, loop_step: int | torch.Tensor) -> int:
        """Return the KV cache layer index for a core layer.

        Add the prelude offset to place core layers after the prelude layers.
        For depth-indexed KV, also add loop_step * num_core_layers. This gives each depth its own cache indices without changing the cache implementation.
        Last-exited KV resolves depth-specific addresses before attention, so we don't need to add anything here.
        """
        if self.loop_cache_policy == "depth_indexed":
            if not isinstance(loop_step, int):
                raise ValueError("Depth-indexed KV requires a scalar loop step")
            return self.num_prelude_layers + loop_step * self.num_core_layers + layer_id

        return self.num_prelude_layers + layer_id

    def coda_cache_layer_index(self, layer_id: int) -> int:
        return self.num_kv_layers - self.num_coda_layers + layer_id

    def attention_sliding_window_sizes(self) -> dict[str, list[int]]:
        """Return the window of each attention layer of the prelude, core and coda, in order.

        A window is the number of preceding tokens a layer attends to, and -1 means full attention.
        """
        return {
            "prelude": [-1] * self.num_prelude_layers,
            "core": [-1] * self.num_core_layers,
            "coda": [-1] * self.num_coda_layers,
        }

    def get_hybrid_layer_ids(self) -> tuple[list[int], list[int]]:
        """Split the KV cache layer indices into sliding-window and full attention layers.

        This is SGLang's get_hybrid_layer_ids over cache layer indices instead of model layers.
        Each core cache layer takes the window of its physical layer; depth-indexed KV repeats
        the core layers once per loop step.
        """
        if self.loop_cache_policy == "last_exited":
            raise ValueError("Hybrid SWA memory does not support last-exited KV.")
        windows = self.attention_sliding_window_sizes()
        kv_windows = [-1] * self.num_kv_layers
        for layer_id, window in enumerate(windows["prelude"]):
            kv_windows[self.prelude_cache_layer_index(layer_id)] = window
        steps = self.loop_steps if self.loop_cache_policy == "depth_indexed" else 1
        for loop_step in range(steps):
            for layer_id, window in enumerate(windows["core"]):
                kv_windows[self.core_cache_layer_index(layer_id, loop_step)] = window
        for layer_id, window in enumerate(windows["coda"]):
            kv_windows[self.coda_cache_layer_index(layer_id)] = window
        swa_attention_layer_ids = [i for i, window in enumerate(kv_windows) if window >= 0]
        full_attention_layer_ids = [i for i, window in enumerate(kv_windows) if window < 0]
        return swa_attention_layer_ids, full_attention_layer_ids

    def cdb_state_spec(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Describe shapes and dtypes of per-token states retained between CDB execution stages."""
        raise NotImplementedError(f"{type(self).__name__} does not support staged state pools")

    def phase_uses_attention(self, phase: Literal["prelude", "core", "coda"]) -> bool:
        """Return whether a phase needs attention metadata, positions, or KV locations.

        Fully looped models can override this to return True only for the core.
        """
        return True

    def get_fused_prelude_embedding(self) -> torch.Tensor | None:
        """Return the embedding table if it can directly initialize the next token.

        The prelude must be an embedding lookup with no injection state.
        The lookup must not require communication.
        Exit initialization must return one FP32 zero per token.
        Return None otherwise.
        """
        return None

    @abstractmethod
    def forward_prelude(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    @abstractmethod
    def core_step(
        self,
        hidden_states: torch.Tensor,
        loop_step: int | torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor: ...

    def init_exit_state(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Initialize per-token exit state from the recurrent state returned by prelude.

        The result is a device tensor with tokens along its first dimension.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement init_exit_state for adaptive decoding"
        )

    def exit_signal(
        self,
        hidden_states: torch.Tensor,
        exit_state: torch.Tensor,
        loop_step: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (exit requested, updated per-token exit state).

        The scheduler determines whether the decision takes effect immediately or after one more core step.
        loop_step is the zero-based core step just executed, either a scalar or one device-tensor entry per token.
        Hidden states, exit state, and per-token loop steps refer to the same tokens in the same row order.
        The signal has shape [batch_size], dtype torch.bool, and the states' device.
        The updated exit state retains its input shape and dtype.
        Both exit methods must support CUDA graph capture without host synchronization.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement exit_signal for adaptive decoding"
        )

    @abstractmethod
    def forward_coda(self, hidden_states: torch.Tensor) -> torch.Tensor: ...

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Execute the model's full forward pass.

        This is used by prefill of both CDB and CB, and for CB decoding.
        """
        hidden_states, injection = self.forward_prelude(input_ids)
        steps = self.prefill_loop_steps if get_global_ctx().batch.is_prefill else self.loop_steps
        for loop_step in range(steps):
            hidden_states = self.core_step(hidden_states, loop_step, injection)
        return self.forward_coda(hidden_states)


class BaseLoopedForCausalLM(BaseLLMModel):
    model: BaseLoopedModel

    def forward(self) -> LogitsProcessorOutput:
        batch = get_global_ctx().batch
        hidden_states = self.model.forward(batch.input_ids)
        return self.logits_processor(batch.input_ids, hidden_states, self.lm_head, batch)

    def forward_coda(self, hidden_states: torch.Tensor) -> LogitsProcessorOutput:
        """Run the transformer coda and compute the logits.

        Loops: the input IDs belong to the prelude and are not set in this phase.
        """
        batch = get_global_ctx().batch
        hidden_states = self.model.forward_coda(hidden_states)
        return self.logits_processor(None, hidden_states, self.lm_head, batch)

    def map_weight_name(self, name: str) -> str | None:
        """Return the runtime name for a checkpoint tensor, or None to skip it."""
        return name

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        """Load checkpoint tensors in the loop of SGLang's Qwen3ForCausalLM.load_weights.

        Loops: map_weight_name renames or skips model-specific tensors first, and the model's
        post_load_weights runs last.
        """
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        tied = getattr(self.config, "tie_word_embeddings", False)
        for checkpoint_name, loaded_weight in weights:
            name = self.map_weight_name(checkpoint_name)
            if name is None:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                elif not (name == "lm_head.weight" and tied):
                    logger.warning(f"Parameter {name} not found in params_dict")

        if hasattr(self, "post_load_weights"):
            self.post_load_weights()
        return loaded_params
