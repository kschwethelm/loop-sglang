from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from loopsgl.distributed import info as distributed_info
from loopsgl.distributed.info import DistributedInfo
from loopsgl.model_loader.loader import DefaultModelLoader
from loopsgl.models import ModelConfig, get_model_class
from loopsgl.utils.hf_transformers.config import get_config
from transformers import Qwen3Config, Qwen3ForCausalLM


def _qwen3_config(tie_word_embeddings: bool) -> Qwen3Config:
    return Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
    )


@pytest.fixture
def checkpoint(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """Save a randomly initialized Transformers model, so tensor names match real checkpoints."""
    config = _qwen3_config(tie_word_embeddings=request.param)
    torch.manual_seed(0)
    hf_model = Qwen3ForCausalLM(config)
    hf_model.save_pretrained(tmp_path)
    return tmp_path


def _load(path: Path, monkeypatch: pytest.MonkeyPatch) -> torch.nn.Module:
    monkeypatch.setattr(distributed_info, "_TP_INFO", DistributedInfo(0, 1))
    model_config = ModelConfig.from_hf(get_config(str(path)))
    with torch.device("cpu"):
        model = get_model_class(model_config.architectures[0])(model_config)
    DefaultModelLoader().load_weights(model, SimpleNamespace(model_path=str(path)))
    return model


@pytest.mark.parametrize("checkpoint", [True, False], indirect=True, ids=["tied", "untied"])
def test_complete_checkpoint_loads(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _load(checkpoint, monkeypatch)
    tensors = safetensors.torch.load_file(checkpoint / "model.safetensors")
    embedding = model.model.embed_tokens.weight
    assert torch.equal(embedding[:64], tensors["model.embed_tokens.weight"])
    if "lm_head.weight" in tensors:
        assert torch.equal(model.lm_head.weight[:64], tensors["lm_head.weight"])
    else:
        assert model.lm_head.weight is embedding


@pytest.mark.parametrize("checkpoint", [True, False], indirect=True, ids=["tied", "untied"])
def test_missing_tensor_raises(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = checkpoint / "model.safetensors"
    tensors = safetensors.torch.load_file(path)
    del tensors["model.layers.1.post_attention_layernorm.weight"]
    safetensors.torch.save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="model.layers.1.post_attention_layernorm.weight"):
        _load(checkpoint, monkeypatch)
