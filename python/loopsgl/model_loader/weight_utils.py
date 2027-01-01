# Adapted from SGLang v0.5.20: python/sglang/srt/model_loader/weight_utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/weight_utils.py
# Removed features: formats other than safetensors, prefetching, mmap options, quantization
# configs other than hf_quant_config.json, and scale remapping.

"""Utilities for downloading and initializing model weights."""

import glob
import json
import os
from collections.abc import Generator
from typing import Any

import safetensors
import torch
from tqdm import tqdm
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from loopsgl.distributed import get_tp_info
from loopsgl.layers.quantization import QuantizationConfig, get_quantization_config
from loopsgl.utils.hf_transformers import download_from_hf


def get_quant_config(model_path: str, hf_config: Any) -> QuantizationConfig | None:
    """Read the quantization config that a checkpoint stores in hf_quant_config.json.

    The file takes precedence over quantization_config in config.json, which names only the
    overall format. Checkpoints with any other quantization are rejected.
    """
    model_folder = download_from_hf(model_path, allow_patterns=["hf_quant_config.json"])
    quant_config_file = os.path.join(model_folder, "hf_quant_config.json")
    if os.path.isfile(quant_config_file):
        with open(quant_config_file) as f:
            config = json.load(f)
        quant_method = config.get("quant_method")
        if quant_method is None:
            raise NotImplementedError(f"{quant_config_file} does not define a quant_method")
        return get_quantization_config(quant_method).from_config(config)
    for config in (hf_config, getattr(hf_config, "text_config", None)):
        if config is not None and getattr(config, "quantization_config", None) is not None:
            raise NotImplementedError(
                "Quantized checkpoints are only supported with an hf_quant_config.json: "
                "the model config defines quantization_config."
            )
    return None


# For models like Mistral-7B-v0.3, there are both sharded
# safetensors files and a consolidated safetensors file.
# Passing both of these to the weight loader functionality breaks.
# So, we use the index_file to
# look up which safetensors files should be used.
def filter_duplicate_safetensors_files(
    hf_weights_files: list[str], hf_folder: str, index_file: str
) -> list[str]:
    # model.safetensors.index.json is a mapping from keys in the
    # torch state_dict to safetensors file holding that weight.
    index_file_name = os.path.join(hf_folder, index_file)
    if not os.path.isfile(index_file_name):
        if len(hf_weights_files) > 1:
            return [
                f for f in hf_weights_files if os.path.basename(f) != "consolidated.safetensors"
            ]
        return hf_weights_files

    # Iterate through the weight_map (weight_name: safetensors files)
    # to identify weights that we should use.
    with open(index_file_name) as f:
        weight_map = json.load(f)["weight_map"]
    weight_files_in_index = {os.path.join(hf_folder, name) for name in weight_map.values()}
    # Fail fast if the index references shard files that are not on disk (e.g. an
    # incomplete or interrupted download).
    missing_files = sorted(f for f in weight_files_in_index if not os.path.isfile(f))
    if missing_files:
        raise RuntimeError(
            f"{index_file} references {len(missing_files)} shard file(s) missing "
            f"from {hf_folder} (incomplete download?): "
            f"{[os.path.basename(f) for f in missing_files]}"
        )
    # Filter out any fields that are not found in the index file.
    return [f for f in hf_weights_files if f in weight_files_in_index]


def get_safetensors_files(model_path: str) -> list[str]:
    """Download the model if needed and list the safetensors files that hold its weights."""
    model_folder = download_from_hf(
        model_path, allow_patterns=["*.safetensors", SAFE_WEIGHTS_INDEX_NAME]
    )
    files = sorted(glob.glob(os.path.join(model_folder, "*.safetensors")))
    files = filter_duplicate_safetensors_files(files, model_folder, SAFE_WEIGHTS_INDEX_NAME)
    if not files:
        raise RuntimeError(f"Cannot find any safetensors files for model {model_path}")
    return files


def safetensors_weights_iterator(
    hf_weights_files: list[str],
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model safetensor files."""
    enable_tqdm = get_tp_info().is_primary()
    for st_file in tqdm(
        hf_weights_files,
        desc="Loading safetensors checkpoint shards",
        disable=not enable_tqdm,
    ):
        with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
            for name in f.keys():
                yield name, f.get_tensor(name)


def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        # Sometimes scalar values aren't considered tensors with shapes
        # so if both param and loaded_weight are a scalar,
        # "broadcast" instead of copy
        param.data.fill_(loaded_weight.item())
    else:
        assert param.size() == loaded_weight.size(), (
            f"Attempted to load weight ({loaded_weight.size()}) into parameter ({param.size()})"
        )

        param.data.copy_(loaded_weight)


def initialize_dummy_weights(
    model: torch.nn.Module,
    low: float = -1e-3,
    high: float = 1e-3,
    seed: int = 1234,
) -> None:
    """Initialize model weights with random values.

    The model weights must be randomly initialized for accurate performance
    measurements. Additionally, the model weights should not cause NaNs in the
    forward pass. We empirically found that initializing the weights with
    values between -1e-3 and 1e-3 works well for most models.

    We use per-parameter random seed, so that dummy weights are consistent,
    even if the model is partitioned across multiple devices. When the seed
    is fixed, the random values generated by this function only depends on
    the parameter's number of elements and its data type.
    """
    for param in model.state_dict().values():
        if param.dtype == torch.uint8:
            # Packed FP4 values and UE8M0 block scales, where 127 is 2**0.
            param.fill_(127)
        elif torch.is_floating_point(param):
            generator = torch.Generator(device=param.data.device)
            generator.manual_seed(seed)
            if torch.finfo(param.dtype).bits < 16:
                # uniform_ doesn't support < 16-bit datatypes (FP8)
                tmp_param = param.data.to(torch.float16).uniform_(low, high, generator=generator)
                param.data.copy_(tmp_param.to(param.dtype))
            else:
                param.uniform_(low, high, generator=generator)
