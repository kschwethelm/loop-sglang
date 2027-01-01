# Adapted from SGLang main (commit 833eee7):
# test/registered/unit/managers/test_batch_result_processor_spec_grammar.py and
# test/registered/unit/managers/test_output_streamer_customized_info.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every test except the ones of the reasoning-token count and of the request
# stats, the time stats, and the reasoning-token tests of lookahead tokens, request-selected end
# tokens and start tags that the model opens itself.
# Global context: the batch result processor builds the output rows, which SGLang's output
# streamer does; tests use unittest.TestCase for CustomTestCase.
"""Unit tests for the token counts that the batch result processor reports."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from loopsgl.core import Req, SamplingParams
from loopsgl.managers.io_struct import RequestOutputStats
from loopsgl.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)


def _make_processor(think_end_ids: list[int] | None = None) -> SchedulerBatchResultProcessor:
    cache_manager = Mock()
    cache_manager.lazy_free_region = nullcontext
    return SchedulerBatchResultProcessor(
        tokenizer=Mock(),
        eos_token_ids=set(),
        cache_manager=cache_manager,
        decode_manager=Mock(),
        free_req_resources=Mock(),
        prefix_insert_limit=lambda req: None,
        loop_steps=1,
        prefill_loop_steps=1,
        think_end_ids=think_end_ids,
    )


def _make_req(max_new_tokens: int = 128, require_reasoning: bool = False) -> Req:
    return Req(
        0,
        torch.tensor([1, 2, 3], dtype=torch.int32),
        SamplingParams(max_new_tokens=max_new_tokens),
        require_reasoning=require_reasoning,
    )


class TestReasoningTokenAccounting(unittest.TestCase):
    def test_multi_token_end_can_span_decode_steps(self):
        req = _make_req(require_reasoning=True)
        processor = _make_processor(think_end_ids=[7, 8])

        processor._maybe_update_reasoning_tokens(req, [10, 7])
        processor._maybe_update_reasoning_tokens(req, [8, 11])

        self.assertEqual(req.reasoning_tokens, 3)
        self.assertTrue(req._is_reasoning_over)


class TestRequestStats(unittest.TestCase):
    def test_request_stats_go_out_on_first_output_retraction_and_finish(self):
        """A request's stats go out with its first output, with the first
        output after each retraction, and with its finished row; other rows
        carry none, so they keep the values last sent."""
        processor = _make_processor()
        req = _make_req(max_new_tokens=5)
        req.cached_tokens = 2

        def output(finished: bool = False) -> RequestOutputStats | None:
            [row] = processor.process_batch_result(
                SimpleNamespace(
                    batch=SimpleNamespace(is_prefill=False), reqs=[req], is_middle_chunks=[False]
                ),
                SimpleNamespace(next_tokens_cpu=torch.tensor([7])),
            )
            self.assertEqual(row.finished, finished)
            return row.request_stats

        first = output()
        self.assertEqual(
            (first.cached_tokens, first.cached_tokens_details, first.retraction_count),
            (2, {"device": 2, "host": 0}, 0),
        )
        self.assertIsNone(output())

        req.device_len = req.total_len
        req.reset_for_retract()
        self.assertEqual(output().retraction_count, 1)
        self.assertIsNone(output())

        self.assertEqual(output(finished=True).retraction_count, 1)


if __name__ == "__main__":
    unittest.main()
