# Adapted from SGLang v1.0.1: python/sglang/srt/layers/quantization/__init__.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.

from __future__ import annotations

from typing import Dict, Type

from .base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
    method_has_implemented_embedding,
)
from .inkling2 import Inkling2QuantConfig
from .unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)

QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {
    "inkling2": Inkling2QuantConfig,
}


def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    return QUANTIZATION_METHODS[quantization]


__all__ = [
    "QUANTIZATION_METHODS",
    "get_quantization_config",
    "Inkling2QuantConfig",
    "FusedMoEMethodBase",
    "LinearMethodBase",
    "QuantizationConfig",
    "QuantizeMethodBase",
    "method_has_implemented_embedding",
    "UnquantizedEmbeddingMethod",
    "UnquantizedFusedMoEMethod",
    "UnquantizedLinearMethod",
]
