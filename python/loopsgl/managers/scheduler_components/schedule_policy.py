# Adapted from SGLang v1.0.1: python/sglang/srt/managers/schedule_policies/{planner.py,policy.py,
# rankers/lpm.py}.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: the other policies, request priorities, bounded LPM, external KV stores, the
# refresh of waiting prefixes under FCFS.
from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Set, Tuple

if TYPE_CHECKING:
    from loopsgl.core import Req
    from loopsgl.managers.scheduler_components.cache import CacheManager

# Requests with at most this many cached tokens are checked for prefixes shared within the
# waiting queue.
IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD = 32
# A checked request sharing at least this many tokens with one ahead of it in the waiting queue
# is deprioritized.
IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD = 32
# Bounds the prefix matching per round; a longer waiting queue runs as FCFS.
WAITING_QUEUE_PREFIX_MATCH_MAX = 128


class SchedulePolicy(Enum):
    LPM = "lpm"  # longest prefix match
    FCFS = "fcfs"  # first come first serve


class SchedulePlanner:
    """Ranks the waiting queue under the configured policy."""

    def __init__(self, policy: str, cache_manager: CacheManager) -> None:
        self.policy = SchedulePolicy(policy)
        self.cache_manager = cache_manager
        if not cache_manager.supports_prefix_sharing():
            self.policy = SchedulePolicy.FCFS

    def calc_priority(self, waiting_queue: List[Req]) -> List[Req]:
        """Return the waiting requests in the order the policy admits them."""
        if (
            self.policy == SchedulePolicy.FCFS
            or not 1 < len(waiting_queue) <= WAITING_QUEUE_PREFIX_MATCH_MAX
        ):
            return waiting_queue
        matched, deprioritized = self._compute_prefix_matches(waiting_queue)
        return sorted(
            waiting_queue,
            key=lambda r: float("inf") if r.uid in deprioritized else -matched[r.uid],
        )

    def _compute_prefix_matches(self, waiting_queue: List[Req]) -> Tuple[Dict[int, int], Set[int]]:
        """Return the cached tokens per request, and the requests that should wait.

        Of the requests with almost nothing cached that share a prefix, only one runs, so the
        shared prefix is computed once.
        """
        matched: Dict[int, int] = {}
        temporary_deprioritized: Set[int] = set()
        threshold = IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
        # SGLang matches the first tokens in a temporary radix tree. Only a match of all of them
        # counts, which a set finds as well.
        in_batch_prefixes: Set[Tuple[Any, bytes]] = set()
        for r in waiting_queue:
            match = self.cache_manager.match_req(r)
            matched[r.uid] = (match.host_handle or match.cuda_handle).cached_len
            if matched[r.uid] > IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD or r.input_len < threshold:
                continue
            key = (r.extra_key, r.fill_ids[:threshold].numpy().tobytes())
            if key in in_batch_prefixes:
                temporary_deprioritized.add(r.uid)
            in_batch_prefixes.add(key)
        return matched, temporary_deprioritized
