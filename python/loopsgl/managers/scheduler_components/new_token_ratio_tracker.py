# Adapted from SGLang main (833eee79):
# python/sglang/srt/managers/scheduler_components/new_token_ratio_tracker.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Global context: from_config takes schedule_conservativeness, where SGLang reads
# get_schedule(), and the LOOPSGL_* variables replace the SGLANG_* ones.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from loopsgl.env import ENV

if TYPE_CHECKING:
    from loopsgl.core import Req


@dataclass(slots=True, kw_only=True)
class NewTokenRatioTracker:
    init: float
    min: float
    decay: float
    current: float

    @classmethod
    def from_config(cls, schedule_conservativeness: float) -> NewTokenRatioTracker:
        init = min(
            ENV.INIT_NEW_TOKEN_RATIO.value * schedule_conservativeness,
            1.0,
        )
        min_ratio = min(
            init * ENV.MIN_NEW_TOKEN_RATIO_FACTOR.value,
            1.0,
        )
        decay = (init - min_ratio) / ENV.NEW_TOKEN_RATIO_DECAY_STEPS.value
        return cls(init=init, min=min_ratio, decay=decay, current=init)

    def decay_step(self) -> None:
        self.current = max(self.current - self.decay, self.min)

    def reset(self) -> None:
        self.current = self.init

    @staticmethod
    def estimate_new_token_ratio_after_retract(reqs: Sequence[Req]) -> float:
        total_decoded_tokens = sum(len(r.output_ids) for r in reqs)
        total_max_new_tokens = sum(r.sampling_params.max_new_tokens for r in reqs)

        new_estimate_ratio = (total_decoded_tokens + ENV.RETRACT_DECODE_STEPS.value * len(reqs)) / (
            total_max_new_tokens + 1
        )  # avoid zero division
        new_estimate_ratio = min(1.0, new_estimate_ratio)
        return new_estimate_ratio
