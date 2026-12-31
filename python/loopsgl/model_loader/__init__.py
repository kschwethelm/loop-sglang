# Adapted from SGLang v0.5.20: python/sglang/srt/model_loader/__init__.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: get_model takes an EngineConfig, where SGLang takes ModelConfig, LoadConfig and
# DeviceConfig.

from __future__ import annotations

from typing import TYPE_CHECKING

from .loader import BaseModelLoader, get_model_loader

if TYPE_CHECKING:
    from loopsgl.model_executor.config import EngineConfig
    from loopsgl.models import BaseLLMModel


def get_model(*, engine_config: EngineConfig) -> BaseLLMModel:
    loader = get_model_loader(engine_config.use_dummy_weight)
    return loader.load_model(engine_config=engine_config)


__all__ = ["get_model", "get_model_loader", "BaseModelLoader"]
