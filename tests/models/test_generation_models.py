# Adapted from SGLang v0.5.20: test/registered/e2e/models/test_generation_models.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: CI registration, the CI and full model lists, Mamba conv dtype overrides
# and the ONLY_RUN filter.
# Config: models run as pytest parameters marked cuda instead of unittest methods.
# Loops: ModelCase.hf_use_cache lets the Transformers reference generate without its KV cache.

"""Compare Loop-SGLang's greedy outputs and top log-probabilities with Hugging Face Transformers.

Huginn is not covered: its remote modeling code declares tied weights in a format that
Transformers 5 rejects when building the model.
"""

import dataclasses
import multiprocessing as mp
from typing import List, Optional

import pytest
import torch
from loopsgl.test.runners import (
    DEFAULT_PROMPTS,
    HFRunner,
    SRTRunner,
    check_close_model_outputs,
)


@dataclasses.dataclass
class ModelCase:
    model_path: str
    tp_size: int = 1
    prefill_tolerance: float = 5e-2
    decode_tolerance: float = 6e-2  # Increased to fix numerical error in issue #8614.
    rouge_l_tolerance: float = 1
    skip_long_prompt: bool = False
    trust_remote_code: bool = False
    attention_backend: Optional[str] = None
    # Loops: Transformers generates without its KV cache when the reference's cache is broken.
    hf_use_cache: bool = True


ALL_MODELS = [
    ModelCase("Qwen/Qwen3-0.6B"),
    # Dory's float16 decode differs from Transformers by up to 0.086; against a float32 reference,
    # Loop-SGLang's error is no larger than Transformers' own float16 error.
    ModelCase("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", decode_tolerance=1e-1),
    # The Ouro fork's remote code decodes degenerate text from Transformers' KV cache.
    # Ouro's float16 decode differs from Transformers' cache-free decode by up to 0.07 on an A100.
    ModelCase(
        "KristianS7/Ouro-1.4B", decode_tolerance=8e-2, trust_remote_code=True, hf_use_cache=False
    ),
]

TORCH_DTYPES = [torch.float16]


@pytest.fixture(scope="module", autouse=True)
def _spawn_start_method():
    mp.set_start_method("spawn", force=True)


def assert_close_logits_and_output_strs(
    prompts: List[str],
    model_case: ModelCase,
    torch_dtype: torch.dtype,
) -> None:
    model_path = model_case.model_path
    max_new_tokens = 32

    with HFRunner(
        model_path,
        torch_dtype=torch_dtype,
        model_type="generation",
        trust_remote_code=model_case.trust_remote_code,
        use_cache=model_case.hf_use_cache,
    ) as hf_runner:
        hf_outputs = hf_runner.forward(prompts, max_new_tokens=max_new_tokens)

    with SRTRunner(
        model_path,
        tp_size=model_case.tp_size,
        torch_dtype=torch_dtype,
        model_type="generation",
        attention_backend=model_case.attention_backend,
    ) as srt_runner:
        srt_outputs = srt_runner.forward(prompts, max_new_tokens=max_new_tokens)

    check_close_model_outputs(
        hf_outputs=hf_outputs,
        srt_outputs=srt_outputs,
        prefill_tolerance=model_case.prefill_tolerance,
        decode_tolerance=model_case.decode_tolerance,
        rouge_l_tolerance=model_case.rouge_l_tolerance,
        debug_text=f"model_path={model_path} prompts={prompts}",
    )


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("torch_dtype", TORCH_DTYPES, ids=str)
@pytest.mark.parametrize("model_case", ALL_MODELS, ids=lambda case: case.model_path)
def test_all_models(model_case: ModelCase, torch_dtype: torch.dtype) -> None:
    # Skip long prompts for models that do not have a long context
    prompts = DEFAULT_PROMPTS
    if model_case.skip_long_prompt:
        prompts = [p for p in DEFAULT_PROMPTS if len(p) < 1000]

    # Assert the logits and output strs are close
    assert_close_logits_and_output_strs(prompts, model_case, torch_dtype)
