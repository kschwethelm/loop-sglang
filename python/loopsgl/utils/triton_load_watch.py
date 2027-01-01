# Adapted from SGLang v1.0.1: python/sglang/srt/utils/triton_load_watch.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the warning about a load with little free device memory, and support for
# Triton builds without these hooks.
"""Detect Triton kernels that compile or load after the scheduler starts serving.

Triton compiles a variant of a kernel for each new combination of its compile-time arguments and
loads it at its first launch. Both stall the scheduler: a compilation for one to two seconds, and a
load from the disk cache for up to half a second.

Once ``mark_serving_started()`` has been called, this module warns when an uncached compilation
takes at least one second. Set ``LOOPSGL_CRASH_ON_TRITON_LOAD_AFTER_READY=1`` to raise on every
late load instead. The hooks only run for compilations and first loads.

The server's warmup request runs after ``mark_serving_started()``, so crash mode only suits
kernels that load while the engine starts.
"""

from __future__ import annotations

from typing import Any

import triton.knobs as knobs

from loopsgl.env import ENV
from loopsgl.utils import init_logger

logger = init_logger(__name__)

_serving_started = False
_prev_compile_listener = None
_installed = False


def install() -> None:
    """Install the diagnostics (idempotent; chains pre-existing hooks)."""
    global _installed, _prev_compile_listener
    if _installed:
        return
    _prev_compile_listener = knobs.compilation.listener
    knobs.runtime.kernel_load_start_hook.add(_on_kernel_load)
    knobs.compilation.listener = _on_compilation
    _installed = True


def mark_serving_started() -> None:
    """Arm diagnostics for subsequent Triton compilations and device-loads."""
    global _serving_started
    _serving_started = True


def _on_compilation(
    *,
    src: Any,
    metadata: dict[str, Any],
    metadata_group: dict[str, Any],
    times: Any,
    cache_hit: bool,
) -> None:
    if _prev_compile_listener is not None:
        _prev_compile_listener(
            src=src,
            metadata=metadata,
            metadata_group=metadata_group,
            times=times,
            cache_hit=cache_hit,
        )
    if not _serving_started or cache_hit:
        return
    compile_time_secs = times.total / 1e6
    if compile_time_secs < ENV.TRITON_SLOW_COMPILE_THRESHOLD_SECS.value:
        return
    logger.warning(
        "Triton kernel '%s' took %.2f s to compile after serving started. "
        "Serving-time compilation can stall the engine; pre-compile it during "
        "engine init.",
        src.name,
        compile_time_secs,
    )


def _on_kernel_load(module: Any, function: Any, name: str, metadata_group: Any, hash: str) -> None:
    if _serving_started and ENV.CRASH_ON_TRITON_LOAD_AFTER_READY:
        raise RuntimeError(
            f"Triton kernel '{name}' device-loaded after serving started. "
            "Pre-load it during engine init."
        )
