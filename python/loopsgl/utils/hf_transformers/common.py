"""Hugging Face helpers shared by config, tokenizer, and weight loading."""

import logging
import os
from typing import Dict, List, Optional, Type

from huggingface_hub import snapshot_download
from tqdm.asyncio import tqdm
from transformers import AutoConfig, GenerationConfig, PretrainedConfig

from loopsgl.configs import Dory2Config, DoryConfig, HuginnConfig, OuroConfig

# Adapted from SGLang v0.5.20: python/sglang/srt/utils/hf_transformers/common.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# get_config loads these classes even where Transformers has a native config of the same type.
_CONFIG_CLASSES: List[Type[PretrainedConfig]] = [
    OuroConfig,
    HuginnConfig,
    DoryConfig,
    Dory2Config,
]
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

logger = logging.getLogger(__name__)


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


# Adapted from SGLang main (commit 833eee7): python/sglang/srt/hf_transformers/common.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: GGUF checkpoints and remote code.
def get_generation_config(
    model: str,
    revision: Optional[str] = None,
    **kwargs,
):
    try:
        return GenerationConfig.from_pretrained(model, revision=revision, **kwargs)
    except (FileNotFoundError, OSError) as e:
        # A missing generation_config.json is normal for many checkpoints and
        # is surfaced by HF as a generic OSError (not FileNotFoundError). Treat
        # it as benign and proceed without a generation config, at DEBUG level
        # so normal startup logs stay quiet.
        logger.debug(
            "No generation config for %s: %s. Proceeding without it.",
            model,
            e,
        )
        return None
