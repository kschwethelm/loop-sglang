# Adapted from SGLang v0.5.20: python/sglang/srt/model_loader/loader.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/loader.py
# Global context: the loaders take an EngineConfig, where SGLang passes ModelConfig, LoadConfig and
# DeviceConfig, and models are built from Loop-SGLang's ModelConfig.
# Removed features: load formats other than safetensors and dummy weights, quantization configs
# (checkpoints with a quantization_config are rejected), remote, sharded and layered loading,
# draft models and model downloads ahead of loading.
# DefaultModelLoader raises for parameters the checkpoint leaves unloaded, as vLLM's
# DefaultModelLoader.load_weights does (vllm/model_executor/model_loader/default_loader.py).

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from loopsgl.models import get_model_class
from loopsgl.utils import init_logger

from .utils import set_default_torch_dtype
from .weight_utils import (
    get_safetensors_files,
    initialize_dummy_weights,
    safetensors_weights_iterator,
)

if TYPE_CHECKING:
    from loopsgl.model_executor.config import EngineConfig
    from loopsgl.models import BaseLLMModel

logger = init_logger(__name__)


def reject_quantized(hf_config: Any) -> None:
    """Fail on checkpoints that declare a quantization_config, which no layer supports yet."""
    configs = [hf_config, getattr(hf_config, "text_config", None)]
    for config in configs:
        if config is not None and getattr(config, "quantization_config", None) is not None:
            raise NotImplementedError(
                "Quantized checkpoints are not supported: the model config defines "
                "quantization_config."
            )


def _initialize_model(engine_config: EngineConfig) -> BaseLLMModel:
    """Initialize a model with the given configurations."""
    model_config = engine_config.model_config
    if not model_config.architectures:
        raise ValueError("The model config does not define architectures")
    model_class = get_model_class(model_config.architectures[0])
    return model_class(model_config, quant_config=None, prefix="")


def _post_load_weights(model: nn.Module) -> None:
    # Loaders that bypass `model.load_weights()` (dummy weights) must trigger the model's
    # post-load fixup explicitly; `model.load_weights()` would normally do it internally.
    if hasattr(model, "post_load_weights"):
        model.post_load_weights()


def _process_weights_after_loading(model: nn.Module) -> None:
    for _, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(module)


class BaseModelLoader(ABC):
    """Base class for model loaders."""

    @abstractmethod
    def load_weights(self, model: BaseLLMModel, engine_config: EngineConfig) -> None:
        """Fill the parameters of a constructed model."""
        raise NotImplementedError

    def load_model(self, *, engine_config: EngineConfig) -> BaseLLMModel:
        reject_quantized(engine_config.hf_config)
        device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with set_default_torch_dtype(engine_config.dtype), torch.inference_mode():
            with device:
                model = _initialize_model(engine_config)
            self.load_weights(model, engine_config)
            _process_weights_after_loading(model)
        logger.info(
            f"Loaded model weights on rank {engine_config.tp_info.rank} in "
            f"{time.perf_counter() - start:.1f} s, "
            f"peak memory {torch.cuda.max_memory_allocated(device) / (1 << 30):.2f} GiB"
        )
        return model.eval()


class DefaultModelLoader(BaseModelLoader):
    """Model loader that can load safetensors files from local disk or the Hugging Face Hub."""

    def load_weights(self, model: BaseLLMModel, engine_config: EngineConfig) -> None:
        files = get_safetensors_files(engine_config.model_path)
        weights_to_load = {name for name, _ in model.named_parameters()}
        loaded_weights = model.load_weights(safetensors_weights_iterator(files))
        weights_not_loaded = weights_to_load - loaded_weights
        if weights_not_loaded:
            raise ValueError(
                f"Following weights were not initialized from checkpoint: {weights_not_loaded}"
            )


class DummyModelLoader(BaseModelLoader):
    """Model loader that will set model weights to random values."""

    def load_weights(self, model: BaseLLMModel, engine_config: EngineConfig) -> None:
        # NOTE(woosuk): For accurate performance evaluation, we assign
        # random values to the weights.
        initialize_dummy_weights(model)
        _post_load_weights(model)


def get_model_loader(use_dummy_weight: bool) -> BaseModelLoader:
    """Get a model loader based on the load format."""
    if use_dummy_weight:
        return DummyModelLoader()
    return DefaultModelLoader()
