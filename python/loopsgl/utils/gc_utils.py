# Adapted from SGLang v1.0.1: python/sglang/srt/utils/gc_utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: collection logging, garbage collection thresholds, and freezing on idle.

from __future__ import annotations

import gc
import logging

from loopsgl.utils import init_logger

logger = init_logger(__name__)


def gc_object_counts() -> tuple[int, int, int]:
    return len(gc.get_objects(0)), len(gc.get_objects(1)), len(gc.get_objects(2))


def freeze_gc(context: str) -> None:
    # Collect first, so cycles that are already garbage are freed, not frozen.
    gc.collect()
    if not logger.isEnabledFor(logging.DEBUG):
        gc.freeze()
        return
    g0_before, g1_before, g2_before = gc_object_counts()
    gc.freeze()
    g0_after, g1_after, g2_after = gc_object_counts()
    logger.debug(
        f"Freezing GC in {context} process. "
        f"gen0: {g0_before}->{g0_after}, "
        f"gen1: {g1_before}->{g1_after}, "
        f"gen2: {g2_before}->{g2_after}"
    )
