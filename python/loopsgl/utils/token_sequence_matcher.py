# Adapted from SGLang main (commit 833eee7): python/sglang/srt/utils/token_sequence_matcher.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.

from __future__ import annotations

from typing import Sequence


class TokenSequenceMatcher:
    def __init__(self, pattern: Sequence[int]):
        if not pattern:
            raise ValueError("pattern must contain at least one token")
        self.pattern = tuple(pattern)
        self.prefix_lengths = self._build_prefix_lengths()

    def _build_prefix_lengths(self) -> tuple[int, ...]:
        prefix_lengths = [0] * len(self.pattern)
        matched = 0
        for index in range(1, len(self.pattern)):
            while matched > 0 and self.pattern[index] != self.pattern[matched]:
                matched = prefix_lengths[matched - 1]
            if self.pattern[index] == self.pattern[matched]:
                matched += 1
            prefix_lengths[index] = matched
        return tuple(prefix_lengths)

    def __len__(self) -> int:
        return len(self.pattern)

    def advance(self, matched: int, token: int) -> int:
        while matched > 0 and token != self.pattern[matched]:
            matched = self.prefix_lengths[matched - 1]
        if token == self.pattern[matched]:
            matched += 1
        return matched
