"""Hugging Face tokenizer loading."""

import json
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast
from transformers.utils.hub import cached_file

from ..logger import init_logger

logger = init_logger(__name__)


# Adapted from SGLang v0.5.20: python/sglang/srt/utils/hf_transformers/tokenizer.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
def _fix_v5_tokenizer_components(tokenizer: PreTrainedTokenizerBase, model_path: str) -> None:
    """Restore tokenizer.json components that a Transformers v5 tokenizer class replaces.

    Some classes rebuild these components from their own defaults.
    The GPT-2 class drops the digit splitting of Ouro checkpoints.
    The Llama class replaces the normalizer of checkpoints without a pre-tokenizer.
    """
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None:
        return
    path = cached_file(model_path, "tokenizer.json", _raise_exceptions_for_missing_entries=False)
    if path is None:
        return
    raw = Tokenizer.from_file(path)
    raw_pre = type(raw.pre_tokenizer).__name__
    loaded_pre = type(backend.pre_tokenizer).__name__
    if raw_pre != loaded_pre:
        logger.info(
            "Restoring tokenizer.json components for %s: pre-tokenizer %s -> %s",
            model_path,
            loaded_pre,
            raw_pre,
        )
        backend.normalizer = raw.normalizer
        backend.pre_tokenizer = raw.pre_tokenizer
        backend.decoder = raw.decoder


# Adapted from SGLang v0.5.20: python/sglang/srt/utils/hf_transformers/tokenizer.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
def _fix_v5_add_bos_eos_token(tokenizer: PreTrainedTokenizerBase, model_path: str) -> None:
    """Restore the add_bos_token and add_eos_token flags that Transformers v5 ignores.

    Checkpoints whose tokenizer.json post-processor omits BOS rely on these flags.
    Only tokenizer classes that honor the flags in Transformers v4 are restored.
    """
    path = cached_file(
        model_path, "tokenizer_config.json", _raise_exceptions_for_missing_entries=False
    )
    if path is None:
        return
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)
    if config.get("tokenizer_class") not in {
        "LlamaTokenizer",
        "LlamaTokenizerFast",
        "CodeLlamaTokenizer",
        "CodeLlamaTokenizerFast",
        "GemmaTokenizer",
        "GemmaTokenizerFast",
        "CohereTokenizerFast",
    }:
        return

    changed = False
    for attr, default in (("add_bos_token", True), ("add_eos_token", False)):
        value = config.get(attr)
        if value is None:
            value = default
        # As in SGLang, fast tokenizers never append EOS through this flag.
        if attr == "add_eos_token" and isinstance(tokenizer, PreTrainedTokenizerFast):
            value = default
        if getattr(tokenizer, attr, None) != value:
            # The public properties read these private attributes.
            setattr(tokenizer, f"_{attr}", value)
            changed = True
    if changed and hasattr(tokenizer, "update_post_processor"):
        tokenizer.update_post_processor()


def get_tokenizer(tokenizer_name: str) -> PreTrainedTokenizerBase:
    # SGLang decodes token text verbatim, without removing spaces before punctuation.
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, clean_up_tokenization_spaces=False)
    _fix_v5_tokenizer_components(tokenizer, tokenizer_name)
    _fix_v5_add_bos_eos_token(tokenizer, tokenizer_name)
    return tokenizer
