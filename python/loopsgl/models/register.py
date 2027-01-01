from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import BaseLLMModel

_MODEL_REGISTRY = {
    "Qwen3ForCausalLM": (".qwen3", "Qwen3ForCausalLM"),
    "Qwen3MoeForCausalLM": (".qwen3_moe", "Qwen3MoeForCausalLM"),
    "OuroForCausalLM": (".looped.ouro", "OuroForCausalLM"),
    "RavenForCausalLM": (".looped.huginn", "HuginnForCausalLM"),
    "DoryForCausalLM": (".looped.dory", "DoryForCausalLM"),
    "Dory2ForCausalLM": (".looped.dory2", "Dory2ForCausalLM"),
    "Inkling2LoopForConditionalGeneration": (
        ".looped.inkling2",
        "Inkling2LoopForConditionalGeneration",
    ),
}


def get_model_class(model_architecture: str) -> type[BaseLLMModel]:
    if model_architecture not in _MODEL_REGISTRY:
        raise ValueError(f"Model architecture {model_architecture} not supported")
    module_path, class_name = _MODEL_REGISTRY[model_architecture]
    module = importlib.import_module(module_path, package=__package__)
    return getattr(module, class_name)


__all__ = ["get_model_class"]
