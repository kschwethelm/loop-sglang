# Adapted from SGLang v1.0.1: test/registered/unit/managers/test_schedule_policy.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
"""The order in which the waiting requests are admitted, on CPU."""

from __future__ import annotations

from typing import List

import loopsgl.core as core
import loopsgl.distributed.info as tp_info
import pytest
import torch
from loopsgl.core import Req, SamplingParams
from loopsgl.managers.scheduler_components.cache import CacheManager
from loopsgl.managers.scheduler_components.schedule_policy import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    SchedulePlanner,
)

PAGE = 1


@pytest.fixture
def cache_manager(monkeypatch: pytest.MonkeyPatch) -> CacheManager:
    monkeypatch.setattr(tp_info, "_TP_INFO", tp_info.DistributedInfo(0, 1))
    monkeypatch.setattr(core, "_GLOBAL_CTX", None)
    core.set_global_ctx(core.Context(page_size=PAGE))
    page_table = torch.zeros((4, 512), dtype=torch.int32)
    return CacheManager(4096, PAGE, page_table)


def _req(uid: int, prefix: int, prefix_len: int) -> Req:
    """A request that shares prefix_len tokens with all others of the same prefix."""
    ids = [prefix] * prefix_len + [10_000 + uid] * 40
    return Req(uid, torch.tensor(ids, dtype=torch.int32), SamplingParams())


def _insert(cm: CacheManager, prefix: int, length: int) -> None:
    ids = torch.full((length,), prefix, dtype=torch.int32)
    cm.prefix_cache.insert_prefix(ids, torch.arange(length, dtype=torch.int32))


def _uids(reqs: List[Req]) -> List[int]:
    return [r.uid for r in reqs]


@pytest.mark.parametrize("policy", ["fcfs", "lpm"])
@pytest.mark.parametrize("n", [8, WAITING_QUEUE_PREFIX_MATCH_MAX + 1])
def test_calc_priority_returns_a_permutation(
    cache_manager: CacheManager, policy: str, n: int
) -> None:
    _insert(cache_manager, 1, 50)
    queue = [_req(uid, uid % 3, 50) for uid in range(n)]
    order = SchedulePlanner(policy, cache_manager).calc_priority(list(queue))
    assert sorted(_uids(order)) == _uids(queue)
    if policy == "fcfs" or n > WAITING_QUEUE_PREFIX_MATCH_MAX:
        assert order == queue


def test_longest_cached_prefix_goes_first(cache_manager: CacheManager) -> None:
    _insert(cache_manager, 1, 40)
    _insert(cache_manager, 2, 90)
    queue = [_req(0, 3, 90), _req(1, 1, 90), _req(2, 2, 90), _req(3, 1, 90)]
    order = SchedulePlanner("lpm", cache_manager).calc_priority(queue)
    assert _uids(order) == [2, 1, 3, 0]


def test_one_request_per_uncached_prefix_goes_first(cache_manager: CacheManager) -> None:
    queue = [_req(0, 1, 50), _req(1, 1, 50), _req(2, 2, 50), _req(3, 2, 50), _req(4, 3, 20)]
    order = SchedulePlanner("lpm", cache_manager).calc_priority(queue)
    assert _uids(order) == [0, 2, 4, 1, 3]
