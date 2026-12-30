from __future__ import annotations

import json
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable

import pytest
import torch
from loopsgl import Engine
from loopsgl.core import LoopParams
from loopsgl.managers.scheduler import run_scheduler_process
from loopsgl.managers.scheduler_components.config import CDBConfig

LOOP_STEPS = 4
EOS_TOKENS = [10, 53]  # The random model generates each of them now and then.
MAX_ROUNDING_MARGIN = 0.5  # Largest logprob margin that bf16 rounding may overturn.


def _run_scheduler(config: Any, ack_queue: Any, **kwargs: Any) -> None:
    """Serve a random model that is the same on every GPU and keeps rounding errors small."""
    from loopsgl.managers.cdb_scheduler import CDBScheduler
    from loopsgl.model_executor.model_runner import ModelRunner

    def random_weights(runner: ModelRunner, config: Any) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(0)
        weights = {}
        for name, value in runner.model.state_dict().items():
            weight = torch.randn(value.shape, dtype=value.dtype, generator=generator)
            if "norm" in name:
                weight.fill_(1)
            elif not any(key in name for key in ("embed", "lm_head", "early_exit_gate")):
                weight.mul_(0.1)
            weights[name] = weight.to(runner.device)
        return weights

    ModelRunner._load_weight_state_dict = random_weights
    if config.cdb_config.cpp_scheduler and config.retraction_mode == "none":
        del CDBScheduler._run_coda  # Only memory pressure may hand loop steps back to Python.
    run_scheduler_process(config, ack_queue, **kwargs)


class _TestEngine(Engine):
    run_scheduler_process_func = staticmethod(_run_scheduler)


def _generate(
    checkpoint: Path, requests: list[dict[str, Any]], *, concurrent: bool, **kwargs: Any
) -> tuple[list[dict[str, Any]], int]:
    """Return the outputs of all requests and the number of retractions."""
    engine = _TestEngine(
        str(checkpoint),
        use_dummy_weight=True,
        json_model_override_args=json.dumps({"eos_token_id": EOS_TOKENS}),
        scheduler="cdb",
        loop_params=LoopParams(loop_steps=LOOP_STEPS, exit_threshold=0.5),
        max_running_req=4,
        max_seq_len_override=128,
        chunked_prefill_size=-1,
        attention_backend="fa",
        cuda_graph_bs=[1, 2, 4],
        cuda_graph_max_bs=4,
        cuda_graph_backend_prefill="disabled",
        disable_radix_cache=True,
        **kwargs,
    )
    try:
        if concurrent:
            batch = {key: [request[key] for request in requests] for key in requests[0]}
            outputs = engine.generate(**batch)
        else:
            outputs = [
                engine.generate(**request, return_logprob=True, top_logprobs_num=2)
                for request in requests
            ]
        return outputs, engine.get_internal_state()["num_retracted_reqs"]
    finally:
        engine.shutdown()


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("cpp_scheduler", "loop_cache_policy", "retraction_mode"),
    [
        ("immediate", "shared", "none"),
        ("immediate", "shared", "offload"),
        ("lookahead", "last_exited", "none"),
    ],
)
def test_cpp_scheduler_outputs(
    cpp_scheduler: str,
    loop_cache_policy: str,
    retraction_mode: str,
    tiny_checkpoint: Callable[[str], Path],
) -> None:
    """Concurrent requests on the C++ scheduler match single requests on the Python scheduler."""
    checkpoint = tiny_checkpoint("ouro")
    immediate = cpp_scheduler == "immediate"
    generator = torch.Generator().manual_seed(0)

    def random_ints(low: int, high: int, count: int) -> list[int]:
        return torch.randint(low, high, (count,), generator=generator).tolist()

    requests = [
        {
            "input_ids": random_ints(3, 64, 3 + index),
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 10 + 2 * index,
                "ignore_eos": index % 2 == 0,
                "return_loop_steps": True,
                # The other requests exit where the gate decides.
                "replay_exit_depths": (
                    random_ints(1 if immediate else 2, LOOP_STEPS + 1, 9 + 2 * index)
                    if index % 4 < 2
                    else None
                ),
            },
        }
        for index in range(12)
    ]
    references, _ = _generate(
        checkpoint,
        requests,
        concurrent=False,
        cdb_config=CDBConfig(min_coda_batch_size=1, disable_lookahead_exit=immediate),
        loop_cache_policy=loop_cache_policy,
        retraction_mode="none",
        max_total_tokens=512,
    )
    outputs, num_retractions = _generate(
        checkpoint,
        requests,
        concurrent=True,
        cdb_config=CDBConfig(min_coda_batch_size=1, cpp_scheduler=cpp_scheduler),
        loop_cache_policy=loop_cache_policy,
        retraction_mode=retraction_mode,
        max_total_tokens=512 if retraction_mode == "none" else 64,
    )

    assert (num_retractions > 0) == (retraction_mode == "offload")
    num_early_ends = num_other_exits = 0
    for request, output, reference in zip(requests, outputs, references):
        params, info = request["sampling_params"], output["meta_info"]
        num_early_ends += info["completion_tokens"] < params["max_new_tokens"]
        depths, expected_depths = (
            [depth for _, depth in result["meta_info"]["decode_token_loop_steps"]]
            for result in (output, reference)
        )
        if params["replay_exit_depths"] is not None:
            assert depths == params["replay_exit_depths"][: info["completion_tokens"] - 1]
        pairs = enumerate(zip_longest(output["token_ids"], reference["token_ids"]))
        index, token = next(((i, a) for i, (a, b) in pairs if a != b), (None, None))
        if depths[:index] != expected_depths[:index]:
            num_other_exits += 1
        elif index is not None:
            # Batches round differently, so the second best token may win a close decision.
            best, second = reference["meta_info"]["output_top_logprobs"][index]
            assert best[0] - second[0] <= MAX_ROUNDING_MARGIN
            assert token == second[1] or (token is None and second[1] in EOS_TOKENS)
    assert num_early_ends > 0
    # Rounding may also change a close exit decision, but hardly in several requests.
    assert num_other_exits <= 1
