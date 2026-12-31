# Adapted from SGLang v0.5.20: python/sglang/srt/model_loader/utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: model architecture resolution, which lives in models/register.py.

"""Utilities for selecting and loading models."""

import contextlib
from collections.abc import Iterator

import torch


@contextlib.contextmanager
def set_default_torch_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Sets the default torch dtype to the given dtype."""
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)
