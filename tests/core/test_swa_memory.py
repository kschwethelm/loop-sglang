"""Hybrid SWA memory must reproduce the single-pool logits of a sliding-window looped model."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

# Prompt lengths straddle the chunk size, so some prompts prefill in several chunks.
PROMPT_LENS = (5, 13, 30, 45)
MAX_NEW_TOKENS = (20, 12, 16, 8)
CHUNK_SIZE = 16


def _run_worker(
    checkpoint: Path, out: Path, policy: str, backend: str, page_size: int, mode: str
) -> None:
    """Run one scheduler configuration in a fresh process and save its logits."""
    process = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            str(checkpoint),
            str(out),
            policy,
            backend,
            str(page_size),
            mode,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=240)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
    assert process.returncode == 0, output


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"disable_radix_cache": True}, None),
        ({}, "the radix cache; pass --disable-radix-cache to enable it"),
        ({"disable_radix_cache": True, "scheduler": "cdb", "loop_cache_policy": "shared"}, "CDB"),
        ({"disable_radix_cache": True, "loop_cache_policy": "last_exited"}, "last-exited KV"),
    ],
)
def test_hybrid_swa_memory_fallback(overrides: dict, reason: str | None) -> None:
    """Unsupported settings keep one KV pool; the decision never loads the model config."""
    from loopsgl.distributed import DistributedInfo
    from loopsgl.managers.scheduler_components.config import SchedulerConfig

    config = SchedulerConfig(
        model_path="unused", tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16, **overrides
    )
    assert config.hybrid_swa_unsupported_reason() == reason


def _with_window(checkpoint: Path, window: int) -> Path:
    """Copy a tiny checkpoint with another sliding window."""
    path = checkpoint.with_name(f"{checkpoint.name}-window{window}")
    shutil.copytree(checkpoint, path)
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config["sliding_window"] = window
    config_path.write_text(json.dumps(config))
    return path


def _assert_matches_reference(
    checkpoint: Path, policy: str, backend: str, page_size: int, modes: tuple, tmp_path: Path
) -> None:
    results = {}
    for mode in ("reference", *modes):
        out = tmp_path / f"{mode}.pt"
        _run_worker(checkpoint, out, policy, backend, page_size, mode)
        results[mode] = torch.load(out)
    reference = results["reference"]["overlap=False"]
    for mode in modes:
        for overlap, logits in results[mode].items():
            assert logits.keys() == reference.keys(), (mode, overlap)
            for key, expected in reference.items():
                if mode == "hybrid":
                    # Identical batches read identical KV values, so the logits match exactly.
                    torch.testing.assert_close(logits[key], expected, rtol=0, atol=0)
                else:
                    # Retraction changes batch composition, which rounds bf16 differently.
                    torch.testing.assert_close(logits[key], expected, rtol=0.02, atol=0.008)


@pytest.mark.cuda
@pytest.mark.parametrize("policy", ["depth_indexed", "shared"])
@pytest.mark.parametrize(("backend", "page_size"), [("fa", 1), ("fa", 16), ("fi", 1)])
def test_hybrid_swa_memory_matches_single_pool(
    policy: str,
    backend: str,
    page_size: int,
    tiny_checkpoint: Callable[[str], Path],
    tmp_path: Path,
) -> None:
    """Window eviction, SWA admission, and offloaded retraction preserve every sampled step."""
    if backend == "fa" and torch.cuda.get_device_capability()[0] == 8:
        pytest.skip("FlashAttention sliding windows are incorrect on SM8x GPUs")
    checkpoint = tiny_checkpoint("dory")
    _assert_matches_reference(
        checkpoint, policy, backend, page_size, ("hybrid", "pressure"), tmp_path
    )


@pytest.mark.cuda
@pytest.mark.parametrize("policy", ["depth_indexed", "shared"])
def test_hybrid_swa_memory_multi_page_window(
    policy: str, tiny_checkpoint: Callable[[str], Path], tmp_path: Path
) -> None:
    """A window of 20 tokens spans several 16-token pages, and its boundaries fall mid-page."""
    checkpoint = _with_window(tiny_checkpoint("dory"), 20)
    _assert_matches_reference(checkpoint, policy, "auto", 16, ("hybrid",), tmp_path)


@torch.inference_mode()
def _gpu_worker(
    checkpoint: str, out: str, policy: str, backend: str, page_size: int, mode: str, port: int
) -> None:
    """Serve fixed token histories through the CB scheduler and record every final-chunk logit."""
    from loopsgl.core import SamplingParams
    from loopsgl.distributed import DistributedInfo
    from loopsgl.env import ENV
    from loopsgl.kvcache.swa_memory_pool import SWAKVPool
    from loopsgl.managers.io_struct import TokenizedGenerateReqInput
    from loopsgl.managers.scheduler import Scheduler
    from loopsgl.managers.scheduler_components.config import SchedulerConfig
    from loopsgl.model_executor import model_runner

    original_get_model = model_runner.get_model

    def stable_model(*, engine_config: Any) -> Any:
        model = original_get_model(engine_config=engine_config)
        for name, param in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.fill_(1)
            else:
                generator = torch.Generator(device=param.device)
                generator.manual_seed(zlib.crc32(name.encode()))
                param.normal_(0, 0.02, generator=generator)
        if hasattr(model, "post_load_weights"):
            model.post_load_weights()
        return model

    model_runner.get_model = stable_model
    # Evict every two tokens, so decoding reuses SWA rows within these short requests.
    ENV.SWA_EVICTION_INTERVAL.value = 2
    pressure = mode == "pressure"
    # Under pressure, the full pool cannot hold all requests at once, so decoding retracts
    # some, and the SWA pool (0.8 of it) is smaller than the rows the requests write.
    max_total_tokens = (144 if page_size > 1 else 72) if pressure else 512
    config = SchedulerConfig(
        model_path=checkpoint,
        tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16,
        scheduler="cb",
        loop_cache_policy=policy,
        page_size=page_size,
        max_running_req=4,
        chunked_prefill_size=CHUNK_SIZE,
        max_seq_len_override=128,
        max_total_tokens=max_total_tokens,
        swa_full_tokens_ratio=0.8,
        disable_hybrid_swa_memory=mode == "reference",
        attention_backend=backend,
        cuda_graph_bs=[1, 2, 4],
        cuda_graph_max_bs=4,
        use_dummy_weight=True,
        use_pynccl=False,
        nccl_port=port,
        disable_radix_cache=True,
        retraction_mode="offload",
        # Greedy admission fills the pool with prompts, so the decodes under pressure retract.
        admission_policy="greedy",
    )
    scheduler = Scheduler(config)
    runner = scheduler.model_runner
    assert isinstance(runner.kv_cache, SWAKVPool) == (mode != "reference")
    swa_rows = [0]
    if mode != "reference":
        swa_alloc = runner.token_to_kv_pool_allocator.swa_attn_allocator.alloc

        def counted_alloc(need_size: int) -> Any:
            swa_rows[0] += need_size
            return swa_alloc(need_size)

        runner.token_to_kv_pool_allocator.swa_attn_allocator.alloc = counted_alloc
    evicted = [0]
    if mode != "reference":
        retire_window = scheduler.cache_manager.retire_window

        def recorded_retire_window(req: Any, pre_len: int, **kwargs: Any) -> None:
            retire_window(req, pre_len, **kwargs)
            evicted[0] = max(evicted[0], req.kv.swa_evicted_seqlen)

        scheduler.cache_manager.retire_window = recorded_retire_window
    scheduler.receive_msg = lambda blocking=False: []
    scheduler.send_result = lambda reply: None
    sample = runner._sample_logits
    run_batch = scheduler.run_batch
    steps: list[tuple[tuple, torch.Tensor]] = []
    current: list[tuple] = []

    def observed_run_batch(forward_input: Any) -> Any:
        current[:] = [
            (req.uid, req.device_len, middle)
            for req, middle in zip(forward_input.reqs, forward_input.is_middle_chunks)
        ]
        return run_batch(forward_input)

    def prescribed_tokens(logits: torch.Tensor, args: Any, batch: Any) -> torch.Tensor:
        result = sample(logits, args, batch)
        for index, (uid, device_len, middle) in enumerate(current):
            if not middle:
                # Keep logits on the device, so recording them does not serialize the overlap.
                steps.append(((uid, device_len), logits[index].float().clone()))
            result[index] = 8 + (uid + device_len) % 32
        return result

    scheduler.run_batch = observed_run_batch
    runner._sample_logits = prescribed_tokens

    def run(overlap: bool) -> dict:
        ENV.DISABLE_OVERLAP_SCHEDULING.value = not overlap
        scheduler.reset_generation()
        steps.clear()
        for uid, (length, budget) in enumerate(zip(PROMPT_LENS, MAX_NEW_TOKENS)):
            prompt = [1] + [3 + (uid * 7 + index) % 50 for index in range(length - 1)]
            scheduler._process_one_msg(
                TokenizedGenerateReqInput(
                    uid,
                    torch.tensor(prompt, dtype=torch.int32),
                    SamplingParams(max_new_tokens=budget, ignore_eos=True),
                )
            )
        iteration = (
            scheduler._event_loop_overlap_iteration
            if overlap
            else scheduler._event_loop_normal_iteration
        )
        for _ in range(2000):
            if overlap:
                iteration()
            else:
                with scheduler.model_runner_stream_ctx:
                    runner.stream.wait_stream(scheduler.stream)
                    iteration()
            if scheduler.is_fully_idle():
                break
        else:
            cache = scheduler.cache_manager
            swa = cache.swa_allocator
            raise AssertionError(
                "Scheduler failed to make progress: "
                f"running={[(r.uid, r.device_len) for r in scheduler.decode_manager.running_reqs]} "
                f"pending={[(r.uid, r.device_len) for r in scheduler.prefill_manager.pending_list]} "
                f"retracted={scheduler.num_retracted_reqs} free_full={cache.free_size} "
                f"free_swa={swa.swa_available_size() if swa else None}"
            )
        runner.stream.synchronize()
        scheduler.cache_manager.check_integrity()
        logits = {key: value.cpu() for key, value in steps}
        assert len(logits) == len(steps) == sum(MAX_NEW_TOKENS)
        return logits

    try:
        results = {}
        retracted = 0
        for overlap in (False,) if mode == "reference" else (False, True):
            results[f"overlap={overlap}"] = run(overlap)
            retracted += scheduler.num_retracted_reqs
        if mode != "reference":
            # The longest request retires at least two pages of window rows.
            assert evicted[0] >= 2 * page_size, evicted[0]
        if pressure:
            assert retracted > 0
            # Every run writes more window rows than the SWA pool holds, so rows are reused.
            assert swa_rows[0] > 2 * runner.token_to_kv_pool_allocator.size_swa
        torch.save(results, out)
        print(
            f"PASS {mode} {policy} {backend} page_size={page_size} "
            f"retracted={retracted} evicted={evicted[0]}"
        )
    finally:
        scheduler.shutdown()
        for channel in (
            scheduler.recv_from_tokenizer,
            scheduler.send_to_tokenizer,
            scheduler.send_to_detokenizer,
        ):
            channel.stop()
        for addr in (config.zmq_backend_addr, config.zmq_detokenizer_addr):
            Path(addr.removeprefix("ipc://")).unlink(missing_ok=True)


if __name__ == "__main__":
    from loopsgl.utils import get_free_port

    checkpoint, out, policy, backend, page_size, mode = sys.argv[1:]
    _gpu_worker(checkpoint, out, policy, backend, int(page_size), mode, get_free_port())
