"""Hugging Face helpers shared by config, tokenizer, and weight loading."""

import os
from typing import Dict, List, Type

from huggingface_hub import snapshot_download
from tqdm.asyncio import tqdm
from transformers import AutoConfig, PretrainedConfig

from loopsgl.configs import DoryConfig, HuginnConfig, OuroConfig

# Adapted from SGLang v0.5.20: python/sglang/srt/utils/hf_transformers/common.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# get_config loads these classes even where Transformers has a native config of the same type.
_CONFIG_CLASSES: List[Type[PretrainedConfig]] = [OuroConfig, HuginnConfig, DoryConfig]
_CONFIG_REGISTRY: Dict[str, Type[PretrainedConfig]] = {
    cls.model_type: cls for cls in _CONFIG_CLASSES
}

for name, cls in _CONFIG_REGISTRY.items():
    try:
        AutoConfig.register(name, cls)
    except ValueError as e:
        # A native Transformers config keeps its AutoConfig entry.
        if "already used" not in str(e).lower():
            raise


class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def download_from_hf(model_path: str, allow_patterns: List[str]) -> str:
    if os.path.isdir(model_path):
        return model_path
    try:
        return snapshot_download(
            model_path,
            allow_patterns=allow_patterns,
            tqdm_class=DisabledTqdm,
        )
    except Exception as e:
        raise ValueError(
            f"Model path '{model_path}' is neither a local directory nor a valid model ID: {e}"
        )
