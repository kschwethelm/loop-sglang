"""Hugging Face model config loading."""

import functools
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from transformers import AutoConfig, PretrainedConfig, PreTrainedTokenizerBase
from transformers.utils.hub import cached_file

from .common import _CONFIG_REGISTRY


@functools.cache
def _get_config_cached(model: str, json_model_override_args: str = "{}") -> PretrainedConfig:
    config: PretrainedConfig = AutoConfig.from_pretrained(model)
    # Adapted from SGLang v0.5.20: python/sglang/srt/utils/hf_transformers/config.py.
    # Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
    if config.model_type in _CONFIG_REGISTRY:
        config = _CONFIG_REGISTRY[config.model_type].from_pretrained(model)
        config._name_or_path = model
    model_override_args = parse_model_override_args(json_model_override_args)
    for key, value in model_override_args.items():
        current = getattr(config, key, None)
        if isinstance(value, dict) and isinstance(current, PretrainedConfig):
            current.update(value)
        else:
            setattr(config, key, value)
    return config


def parse_model_override_args(value: str) -> Dict[str, Any]:
    """Parse SGLang-style JSON overrides as a model configuration object."""
    overrides = json.loads(value)
    if not isinstance(overrides, dict):
        raise ValueError("json_model_override_args must contain a JSON object")
    return overrides


def get_config(model: str, model_override_args: Dict[str, Any] | None = None) -> PretrainedConfig:
    overrides = json.dumps(model_override_args or {})
    # SGLang gives each model an isolated copy of the cached overridden config.
    return deepcopy(_get_config_cached(model, overrides))


def load_eos_token_ids(
    model_path: str,
    tokenizer: PreTrainedTokenizerBase,
    *,
    hf_config: PretrainedConfig | None = None,
) -> set[int]:
    """Combine model, generation-config, and tokenizer stopping token IDs."""
    config = hf_config if hf_config is not None else get_config(model_path)
    config_eos_token_id = getattr(config, "eos_token_id", None)
    path = cached_file(
        model_path, "generation_config.json", _raise_exceptions_for_missing_entries=False
    )
    generation_eos_token_id = None
    if path is not None:
        with Path(path).open(encoding="utf-8") as file:
            generation_eos_token_id = json.load(file).get("eos_token_id")

    eos_token_ids: set[int] = set()
    for token_ids in (
        config_eos_token_id,
        generation_eos_token_id,
        tokenizer.eos_token_id,
        getattr(tokenizer, "additional_stop_token_ids", None),
    ):
        if isinstance(token_ids, int):
            eos_token_ids.add(token_ids)
        else:
            eos_token_ids.update(token_ids or [])
    return eos_token_ids
