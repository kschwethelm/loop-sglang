# Adapted from SGLang v1.0.1: python/sglang/srt/models/inkling2.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: modules read the active ForwardBatch from the context, and KV and conv states of
# later passes are indexed as BaseLoopedModel does.
# Removed features: checkpoints without a loop, vision and audio inputs, MTP drafts and captured
# hidden states, pipeline parallelism, weight reloads, SM120 and ROCm fusions.

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Literal, Set, Tuple

import torch
from loopsgl.core import get_global_ctx
from loopsgl.distributed import divide, get_tp_info
from loopsgl.kvcache.sconv_pool import SconvType
from loopsgl.layers.quantization import Inkling2QuantConfig, QuantizationConfig
from loopsgl.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from loopsgl.model_loader.weight_utils import default_weight_loader
from loopsgl.utils import add_prefix, nvtx_annotate
from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
from torch import nn

from ..inkling_common.inkling2_attn import (
    QKVR_PROJECTION_NAMES,
    AttentionSources,
    Inkling2Attention,
)
from ..inkling_common.inkling2_attn_res import Inkling2AttnRes, Inkling2AttnResState
from ..inkling_common.inkling2_loop import (
    Inkling2MessageController,
    LoopMessageBank,
    scaled_loop_queries,
    stack_controller_weights,
)
from ..inkling_common.inkling2_moe import (
    Inkling2Experts,
    Inkling2MoE,
    RoutedOutput,
    warm_up_routing,
)
from ..inkling_common.inkling2_norm import RMSNorm
from ..inkling_common.inkling2_sconv import ShortConvolution
from .base import BaseLoopedForCausalLM, BaseLoopedModel

if TYPE_CHECKING:
    from loopsgl.core import ForwardBatch
    from transformers import PretrainedConfig

    from ..config import ModelConfig


class Inkling2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        core_index: int | None,
        quant_config: Inkling2QuantConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        # The position within the looped layers, or None outside of them.
        self.core_index = core_index
        self.is_local = config.layer_types[layer_id] == "hybrid_sliding"
        self.attn = Inkling2Attention(
            config, layer_id, self.is_local, prefix=add_prefix("attn", prefix)
        )
        self.mlp = Inkling2MoE(config, quant_config, prefix=add_prefix("mlp", prefix))
        norm_names = (
            ("attn_norm",) if self.is_local else ("q_input_norm", "k_input_norm", "v_input_norm")
        )
        for name in (*norm_names, "mlp_norm"):
            norm = RMSNorm(config.hidden_size, config.rms_norm_eps, output_dtype=torch.bfloat16)
            setattr(self, name, norm)
        self.attn_sconv = ShortConvolution(
            config.hidden_size, config.conv_kernel_size, SconvType.ATTN
        )
        self.mlp_sconv = ShortConvolution(
            config.hidden_size, config.conv_kernel_size, SconvType.MLP
        )
        self.controllers = (
            nn.ModuleDict(
                {
                    module: Inkling2MessageController(config.hidden_size, config.loop_gate_rank)
                    for module in ("attn", "mlp", "k", "v")
                }
            )
            if core_index is not None
            else None
        )
        self.controller_weights: tuple[torch.Tensor, ...] = ()

    def _attention_input(
        self, streams: tuple[torch.Tensor, ...], messages: LoopMessageBank | None
    ) -> torch.Tensor | AttentionSources:
        if messages is not None:
            # Later passes mix a separate message into each of the Q, K and V inputs,
            # so a local layer's single input stream splits into three.
            assert self.core_index is not None
            mixed = messages.mix(
                self.core_index,
                streams * 3 if self.is_local else streams,
                self.controller_weights,
                "attn",
            )
            if self.is_local:
                return AttentionSources(*self.attn_norm(mixed).unbind(0))
            streams = mixed.unbind(0)
        elif self.is_local:
            return self.attn_norm(streams[0])
        norms = (self.q_input_norm, self.k_input_norm, self.v_input_norm)
        stacked = streams[0].new_empty((3, *streams[0].shape), dtype=torch.bfloat16)
        return AttentionSources(
            *(
                norm(stream, out=out)
                for norm, stream, out in zip(norms, streams, stacked, strict=True)
            )
        )

    @nvtx_annotate("Layer_{}", layer_id_field="layer_id")
    def forward(
        self,
        state: Inkling2AttnResState,
        forward_batch: ForwardBatch,
        *,
        cache_layer_id: int,
        messages: LoopMessageBank | None = None,
    ) -> None:
        """Advance the residual state by one visit, whose KV and conv states are at
        cache_layer_id."""
        attention = self.attn(
            self._attention_input(state.attention_input(self.layer_id), messages),
            forward_batch,
            cache_layer_id=cache_layer_id,
        )
        attention = self.attn_sconv(attention, forward_batch, cache_layer_id=cache_layer_id)
        mlp_input = state.mlp_input(self.layer_id, attention)
        if messages is not None:
            assert self.core_index is not None
            mlp_input = messages.mix(self.core_index, (mlp_input,), self.controller_weights, "mlp")[
                0
            ]
        mlp = self.mlp(self.mlp_norm(mlp_input), combine=forward_batch.is_prefill)
        if isinstance(mlp, RoutedOutput):
            state.finalize_layer_with(
                self.layer_id,
                lambda partial: self.mlp_sconv.routed_decode_epilogue(
                    mlp, attention, partial, forward_batch, cache_layer_id=cache_layer_id
                ),
            )
            return
        mlp = self.mlp_sconv(mlp, forward_batch, cache_layer_id=cache_layer_id)
        state.finalize_layer(self.layer_id, attention, mlp)


class Inkling2LoopModel(BaseLoopedModel):
    """Prelude once, the core num_passes times, then the coda once.

    Every pass starts from the prelude's residual stream; later passes see the
    previous pass only through messages read from the blocks it wrote.
    """

    def __init__(
        self, config: ModelConfig, quant_config: Inkling2QuantConfig, prefix: str = ""
    ) -> None:
        assert config.hf_config is not None
        hf_config = config.hf_config.get_text_config()
        core_start, core_end = hf_config.loop_layer_index_start, hf_config.loop_layer_index_end
        super().__init__(
            loop_steps=config.loop_steps,
            num_prelude_layers=core_start,
            num_core_layers=core_end - core_start,
            num_coda_layers=hf_config.num_hidden_layers - core_end,
            prefill_loop_steps=config.prefill_loop_steps,
            exit_threshold=config.loop_params.exit_threshold,
        )
        _verify_config(config, hf_config)
        self.hf_config = hf_config
        self.sliding_window_size = config.sliding_window_size
        self.embed_tokens = VocabParallelEmbedding(
            hf_config.vocab_size,
            hf_config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.embed_norm = RMSNorm(hf_config.hidden_size, hf_config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                Inkling2DecoderLayer(
                    hf_config,
                    i,
                    i - core_start if core_start <= i < core_end else None,
                    quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(hf_config.num_hidden_layers)
            ]
        )
        self.attn_res = Inkling2AttnRes(
            hf_config.num_hidden_layers,
            hf_config.hidden_size,
            hf_config.n_layers_per_attn_res_block,
            [layer.layer_id for layer in self.layers if layer.is_local],
            normalize_values=True,
        )
        shape = (2 * self.num_core_layers, hf_config.hidden_size)
        self.middle_cycle_cross_pass_queries = nn.Parameter(
            torch.zeros(shape, dtype=torch.float32), requires_grad=False
        )
        self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
            torch.zeros(shape, dtype=torch.float32), requires_grad=False
        )
        self.loop_scaled_queries: torch.Tensor | None = None
        self.norm = RMSNorm(
            hf_config.hidden_size, hf_config.rms_norm_eps, output_dtype=torch.bfloat16
        )

    @property
    def loop_cache_policy(self) -> Literal["depth_indexed", "shared", "last_exited"]:
        return self._loop_cache_policy

    @loop_cache_policy.setter
    def loop_cache_policy(self, policy: Literal["depth_indexed", "shared", "last_exited"]) -> None:
        if policy != "depth_indexed":
            raise ValueError(f"Inkling2 requires depth-indexed KV, not {policy!r}")

    def attention_sliding_window_sizes(self) -> dict[str, list[int]]:
        windows = [self.sliding_window_size if layer.is_local else -1 for layer in self.layers]
        coda_start = self.num_prelude_layers + self.num_core_layers
        return {
            "prelude": windows[: self.num_prelude_layers],
            "core": windows[self.num_prelude_layers : coda_start],
            "coda": windows[coda_start:],
        }

    def sconv_state_dims(self) -> dict[SconvType, int]:
        config = self.hf_config
        kv_dim = divide(config.num_key_value_heads, get_tp_info().size) * config.head_dim
        return {
            SconvType.K: kv_dim,
            SconvType.V: kv_dim,
            SconvType.ATTN: config.hidden_size,
            SconvType.MLP: config.hidden_size,
        }

    @property
    def sconv_kernel_size(self) -> int:
        return self.hf_config.conv_kernel_size

    def prepare_loop(self) -> None:
        """Stack the message controllers and scale their queries after loading."""
        self.loop_scaled_queries = scaled_loop_queries(
            self.middle_cycle_cross_pass_queries.data,
            self.middle_cycle_cross_pass_kv_queries.data,
        )
        for layer in self.layers:
            if layer.controllers is not None:
                layer.controller_weights = stack_controller_weights(layer.controllers)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch = get_global_ctx().batch
        hidden = self.embed_norm(self.embed_tokens(input_ids))
        state = Inkling2AttnResState(self.attn_res, hidden)
        core_start = self.num_prelude_layers
        coda_start = core_start + self.num_core_layers
        for i, layer in enumerate(self.layers[:core_start]):
            layer(state, batch, cache_layer_id=self.prelude_cache_layer_index(i))
        prelude_partial, prelude_blocks = state.partial, list(state.blocks)
        messages = None
        for loop_step in range(self.loop_steps):
            if loop_step:
                assert self.loop_scaled_queries is not None
                bank = (*state.blocks[len(prelude_blocks) + 1 :], state.partial)
                messages = LoopMessageBank(bank, self.loop_scaled_queries)
                state = Inkling2AttnResState(self.attn_res, prelude_partial, list(prelude_blocks))
            for i, layer in enumerate(self.layers[core_start:coda_start]):
                cache_layer_id = self.core_cache_layer_index(i, loop_step)
                layer(state, batch, cache_layer_id=cache_layer_id, messages=messages)
        for i, layer in enumerate(self.layers[coda_start:]):
            layer(state, batch, cache_layer_id=self.coda_cache_layer_index(i))
        return self.norm(state.compute_output())

    # Every pass reads the residual blocks of the prelude and of the previous pass, which a single
    # recurrent state cannot carry, so the phases of the base class do not apply.

    def forward_prelude(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError("Inkling2 only supports full-depth execution")

    def core_step(
        self,
        hidden_states: torch.Tensor,
        loop_step: int | torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError("Inkling2 only supports full-depth execution")

    def forward_coda(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Inkling2 only supports full-depth execution")


def _verify_config(config: ModelConfig, hf_config: PretrainedConfig) -> None:
    passes = hf_config.loop_num_passes
    if config.loop_steps != passes or config.prefill_loop_steps != passes:
        raise ValueError(f"This Inkling2 checkpoint only runs with {passes} loop steps")
    if config.loop_params.exit_threshold is not None:
        raise ValueError("Inkling2 does not support adaptive depth")
    block = hf_config.n_layers_per_attn_res_block
    if hf_config.loop_layer_index_start % block or hf_config.loop_layer_index_end % block:
        raise ValueError("The Inkling2 loop must align with the attention residual blocks")
    required = {
        "q_bias": False,
        "o_bias": False,
        "use_value_norm_no_gamma": True,
        "attn_res_normalize_values": True,
        "use_gate_bias": True,
        "n_shared_experts": 0,
        "scoring_func": "sigmoid",
    }
    for name, value in required.items():
        if getattr(hf_config, name, value) != value:
            raise ValueError(f"Inkling2 requires {name}={value!r}")


class Inkling2LMHead(ParallelLMHead):
    """Compute soft-capped FP32 logits over the valid token ids of the padded vocabulary."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        valid_vocab_size: int,
        final_logit_softcapping: float,
        prefix: str = "",
    ) -> None:
        super().__init__(num_embeddings, embedding_dim, prefix=prefix)
        self.valid_vocab_size = valid_vocab_size
        self.final_logit_softcapping = final_logit_softcapping

    def project(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gather_logits(torch.mm(x, self.weight.T, out_dtype=torch.float32))
        softcap_inplace_logits(logits, self.final_logit_softcapping)
        return logits[:, : self.valid_vocab_size].contiguous()


class Inkling2LoopForConditionalGeneration(BaseLoopedForCausalLM):
    """The language model of looped Inkling 2 checkpoints."""

    def __init__(
        self,
        config: ModelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if not isinstance(quant_config, Inkling2QuantConfig):
            raise ValueError("Inkling2 requires its checkpoint precision metadata")
        if quant_config.unembed_output_dtype != torch.float32:
            raise ValueError("Inkling2 requires FP32 logits")
        self.config = config
        self.quant_config = quant_config
        self.model = Inkling2LoopModel(config, quant_config, prefix=add_prefix("model.llm", prefix))
        hf_config = self.model.hf_config
        self.lm_head = Inkling2LMHead(
            hf_config.vocab_size,
            hf_config.hidden_size,
            valid_vocab_size=config.vocab_size,
            final_logit_softcapping=hf_config.final_logit_softcapping,
            prefix=add_prefix("model.llm.unembed", prefix),
        )

    def map_weight_name(self, name: str) -> str | None:
        name = name.removeprefix("model.")
        if name.startswith(("visual.", "vision.", "audio.", "mtp.")):
            return None
        name = name.replace("llm.unembed.", "lm_head.").replace("llm.embed.", "llm.embed_tokens.")
        for suffix in ("scale", "amax", "outer_scale_denominator"):
            name = name.replace(f"_weight_{suffix}", f"_{suffix}")
        return "model." + name.removeprefix("llm.") if name.startswith("llm.") else name

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        """Load every tensor of the language model once, in the precision that it is stored in."""
        params = dict(self.named_parameters())
        loaded: Set[str] = set()
        packed_shards: dict[str, set[int]] = {}
        for checkpoint_name, weight in weights:
            name = self.map_weight_name(checkpoint_name)
            if name is None:
                continue
            expected_dtype = self.quant_config.tensor_dtypes[checkpoint_name]
            if weight.dtype != expected_dtype:
                raise ValueError(
                    f"{checkpoint_name}: expected {expected_dtype}, got {weight.dtype}"
                )
            shard = None
            for i, projection in enumerate(QKVR_PROJECTION_NAMES):
                if f".attn.{projection}." in name:
                    name = name.replace(f".{projection}.", ".kvqr.")
                    shard = i
                    break
            if name not in params:
                raise ValueError(f"Unrecognized checkpoint tensor: {checkpoint_name}")
            param = params[name]
            if param.dtype != weight.dtype:
                raise ValueError(
                    f"{checkpoint_name}: parameter dtype {param.dtype} would change checkpoint "
                    f"precision {weight.dtype}"
                )
            shards = packed_shards.setdefault(name, set())
            if name in loaded and (shard is None or shard in shards):
                raise ValueError(f"Repeated checkpoint tensor: {checkpoint_name}")
            if shard is None:
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
            else:
                kvqr = self.get_submodule(name.rsplit(".", 1)[0])
                expected_shape = (kvqr.output_sizes[shard], kvqr.input_size)
                if tuple(weight.shape) != expected_shape:
                    raise ValueError(
                        f"{checkpoint_name}: expected shape {expected_shape}, "
                        f"got {tuple(weight.shape)}"
                    )
                param.weight_loader(param, weight, shard)
                shards.add(shard)
            loaded.add(name)
        missing = set(params) - loaded
        for name, shards in packed_shards.items():
            if ".attn.kvqr." in name:
                absent = set(range(len(QKVR_PROJECTION_NAMES))) - shards
                missing.update(f"{name} ({QKVR_PROJECTION_NAMES[i]})" for i in absent)
        if missing:
            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
        self.post_load_weights()
        return loaded

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, Inkling2Experts):
                module.repack_for_marlin()
        num_experts = self.model.hf_config.n_routed_experts
        num_local = divide(num_experts, get_tp_info().size)
        warm_up_routing(num_experts, num_local, self.lm_head.weight.device)
        self.model.attn_res.scale_queries()
        self.model.prepare_loop()


__all__ = ["Inkling2LoopForConditionalGeneration"]
