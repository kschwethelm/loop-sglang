# Adapted from SGLang v0.5.20: python/sglang/srt/models/qwen3_moe.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Adapted from qwen2_moe.py
# Config: modules take Loop-SGLang's ModelConfig, where SGLang passes the Hugging Face config.
# Global context: forwards read positions and the batch from get_global_ctx(), FusedMoE takes
# router logits in place of a TopK output, and the LM head projects the selected rows itself.
# Kernels: forward bodies keep Loop-SGLang's kernels and the fused residual RMSNorm.
# Removed features: Qwen3MoeAttention is Qwen3Attention, whose constructor it shares apart from
# deleted arguments; expert parallelism, EPLB, DeepEP, two-batch overlap, YaRN fusion, dual-chunk
# attention, MTP and EAGLE3 capture, pipeline parallelism, data-parallel attention and
# LayerCommunicator.

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional, Set, Tuple

import torch
from torch import nn

from loopsgl.core import get_global_ctx
from loopsgl.layers import RMSNormFused
from loopsgl.layers.linear import ReplicatedLinear
from loopsgl.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from loopsgl.layers.moe import FusedMoE
from loopsgl.layers.quantization import QuantizationConfig
from loopsgl.model_loader.weight_utils import default_weight_loader
from loopsgl.runtime_context import get_parallel
from loopsgl.utils import add_prefix, init_logger, nvtx_annotate

from .base import BaseLLMModel
from .qwen2_moe import Qwen2MoeModel
from .qwen3 import Qwen3Attention as Qwen3MoeAttention
from .utils import build_lm_head

if TYPE_CHECKING:
    from .config import ModelConfig

logger = init_logger(__name__)


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_parallel().moe_tp_size
        self.ep_size = get_parallel().moe_ep_size
        self.layer_id = layer_id
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        # Removed features: TopK, so the routing arguments go to FusedMoE.
        self.experts = FusedMoE(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            renormalize=config.norm_topk_prob,
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits, _ = self.gate.forward(hidden_states)
        final_hidden_states = self.experts.forward(
            hidden_states=hidden_states, router_logits=router_logits
        )
        return final_hidden_states.view(num_tokens, hidden_dim)


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        rotary_config = config.rotary_config
        self.self_attn = Qwen3MoeAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            layer_id=layer_id,
            rope_theta=rotary_config.base,
            rope_scaling=rotary_config.scaling,
            max_position_embeddings=rotary_config.max_position,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config.hf_config, "attention_bias", False),
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
            is_neox_style=rotary_config.is_neox_style,
        )

        self.layer_id = layer_id

        # Qwen3MoE all layers are sparse and have no nextn now
        self.mlp = Qwen3MoeSparseMoeBlock(
            layer_id=self.layer_id,
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        # Kernels: the fused residual RMSNorm replaces LayerCommunicator.
        self.input_layernorm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(config.hidden_size, eps=config.rms_norm_eps)

    @nvtx_annotate("Layer_{}", layer_id_field="layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class Qwen3MoeModel(Qwen2MoeModel):
    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen3MoeDecoderLayer,
    ) -> None:
        super().__init__(
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            decoder_layer_type=decoder_layer_type,
        )


class Qwen3MoeForCausalLM(BaseLLMModel):
    # Mapping from fused module names to their component weight names.
    # Required for quantization configs (e.g., ModelOpt FP4) to correctly identify
    # which layers should be skipped based on the exclude_modules/ignore list.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: ModelConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = Qwen3MoeModel(config, quant_config, prefix=add_prefix("model", prefix))
        self.lm_head = build_lm_head(config, self.model.embed_tokens, quant_config, prefix)
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def forward(self) -> LogitsProcessorOutput:
        batch = get_global_ctx().batch
        hidden_states = self.model.forward(batch.input_ids)
        return self.logits_processor(batch.input_ids, hidden_states, self.lm_head, batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

        # Pre-define `params_dict` to avoid repeated expensive traversal of model parameters.
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()

        for name, loaded_weight in weights:
            if "mtp" in name:
                continue

            if "rotary_emb.inv_freq" in name:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                # Track if this is an expert weight to enable early skipping
                is_expert_weight = False

                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue

                    # Mark as expert weight regardless of whether we can process it
                    is_expert_weight = True

                    name = name.replace(weight_name, param_name)
                    if name not in params_dict:
                        # Expert weight not on this rank, will be skipped below
                        continue

                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    loaded_params.add(name)
                    break
                else:
                    if is_expert_weight:
                        # This is an expert weight but not mapped to this rank, skip all remaining processing
                        continue

                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if name not in params_dict:
                        continue

                    if name in params_dict.keys():
                        param = params_dict[name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
                        loaded_params.add(name)
                    else:
                        logger.warning(f"Parameter {name} not found in params_dict")
        return loaded_params


__all__ = ["Qwen3MoeForCausalLM"]
