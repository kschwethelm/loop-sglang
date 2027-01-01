# Adapted from SGLang main (commit 833eee7): test/registered/unit/sampling/test_sampling_params.py,
# test/registered/sampling/test_deterministic_gumbel_u1.py and
# test/registered/unit/sampling/test_torch_sampling_top_k_bound.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: tests of fields, deterministic inference and filtered-probability outputs
# that are not ported.
# Global context: the gumbel tests run on CPU through loopsgl's torch port of the murmur hash and
# on CUDA through the Triton kernel; tests use pytest for CustomTestCase.
# Added: the within-path batch-independence and sampling-path tests, the greedy-normalization,
# filler-seed, batch filter and merge, hashed-position and sampler-dispatch tests.
"""Per-request sampling seeds: parameters, the seeded sampler and batch bookkeeping."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from loopsgl.core import Req, SamplingParams
from loopsgl.kernel.murmur_hash import murmur_hash32
from loopsgl.managers.schedule_batch import ScheduleBatch
from loopsgl.model_executor.model_runner import ModelRunner
from loopsgl.model_executor.sample import (
    BatchSamplingArgs,
    Sampler,
    make_sampling_seeds,
    sampling_from_probs_torch,
    top_k_top_p_min_p_sampling_from_probs_torch,
)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
VOCAB_SIZE = 100


# --- sampling_seed ---
def test_sampling_seed_valid() -> None:
    """None (the default) and the int64 min/max boundaries are accepted."""
    SamplingParams(sampling_seed=None).verify()
    SamplingParams(sampling_seed=2**63 - 1).verify()
    SamplingParams(sampling_seed=-(2**63)).verify()


def test_sampling_seed_out_of_range_raises() -> None:
    """verify() rejects a seed outside the int64 range, which the seed tensor cannot hold."""
    with pytest.raises(ValueError):
        SamplingParams(sampling_seed=2**63).verify()
    with pytest.raises(ValueError):
        SamplingParams(sampling_seed=-(2**63) - 1).verify()


def test_sampling_seed_non_int_raises() -> None:
    """verify() rejects a non-integer seed (e.g. a string)."""
    with pytest.raises(ValueError):
        SamplingParams(sampling_seed="100").verify()  # type: ignore[arg-type]


def test_samples_get_distinct_seeds_that_match_rust() -> None:
    """Sample 0 keeps the seed; the others match Rust's for_sample."""
    sp = SamplingParams(sampling_seed=42)
    assert sp.for_sample(0).sampling_seed == 42
    assert sp.for_sample(1).sampling_seed == -7046029254386353089
    assert sp.for_sample(2).sampling_seed == 4354685564936845396


# --- gumbel u == 1 bucket ---
VOCAB = 248320
CUTOFF = 248077
# murmur_hash32(seed, position, 248146) == 0xFFFFFFFF
SEED, POSITION = 6469398791980356130, 7371
U1_COLUMN = 248146


def _sample(logits: torch.Tensor) -> int:
    probs = torch.softmax(logits, dim=-1)
    return int(
        sampling_from_probs_torch(
            probs,
            sampling_seeds=torch.tensor([SEED], device=logits.device),
            positions=torch.tensor([POSITION], device=logits.device),
        ).item()
    )


@pytest.mark.parametrize("device", DEVICES)
def test_hash_reaches_the_u1_bucket(device: str) -> None:
    hashed = murmur_hash32(
        torch.tensor([SEED], device=device),
        torch.tensor([POSITION], device=device),
        torch.tensor([U1_COLUMN], device=device),
    )
    assert int(hashed.view(-1)[0].item()) == 0xFFFFFFFF


@pytest.mark.parametrize("device", DEVICES)
def test_never_samples_masked_token(device: str) -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, VOCAB, dtype=torch.float32).to(device) * 4
    logits[:, CUTOFF:] = float("-inf")
    assert _sample(logits) < CUTOFF


@pytest.mark.parametrize("device", DEVICES)
def test_u1_bucket_does_not_dominate(device: str) -> None:
    # -40 keeps the column's softmax prob representable in fp32 (~1.7e-23);
    # anything much lower underflows to 0 and the column is effectively masked
    logits = torch.zeros(1, VOCAB, device=device, dtype=torch.float32)
    logits[:, U1_COLUMN] = -40.0
    assert _sample(logits) != U1_COLUMN, "u==1 gumbel outlier overrode a ~-52 logprob"


@pytest.mark.cuda
def test_triton_hash_matches_the_cpu_port() -> None:
    seeds = torch.tensor([SEED, -5, 0, 2**63 - 1, -(2**63)], dtype=torch.int64)
    positions = torch.tensor([POSITION, 0, 1, 2**20, 17], dtype=torch.int64)
    columns = torch.arange(4099)
    expected = murmur_hash32(seeds, positions, columns)
    actual = murmur_hash32(seeds.cuda(), positions.cuda(), columns.cuda())
    assert torch.equal(actual.cpu(), expected)


# --- seeded draws ---
BATCH_SIZE = 8


def _probs(seed: int, device: str, vocab: int = 512) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(BATCH_SIZE, vocab, generator=gen) * 3, dim=-1).to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("truncate", [False, True])
def test_seeded_draw_within_a_path_depends_only_on_its_row(device: str, truncate: bool) -> None:
    """Within one sampling path, a row's draw depends on its distribution, seed and position.

    Which path a batch takes depends on the whole batch; see
    test_seeded_draw_depends_on_the_batch_path.
    """
    probs = _probs(11, device)
    seeds = torch.arange(BATCH_SIZE, dtype=torch.int64, device=device) + 7
    positions = torch.arange(BATCH_SIZE, dtype=torch.int64, device=device) * 3

    def sample(rows: list[int], top_ks: torch.Tensor) -> torch.Tensor:
        index = torch.tensor(rows, device=device)
        if not truncate:
            return sampling_from_probs_torch(probs[index], seeds[index], positions[index])
        return top_k_top_p_min_p_sampling_from_probs_torch(
            probs[index].clone(),
            top_ks[index],
            torch.full((len(rows),), 0.9, device=device),
            None,
            False,
            seeds[index],
            positions[index],
        )

    top_ks = torch.tensor([16, 32, 4, 512, 8, 64, 2, 12], dtype=torch.int32, device=device)
    full = sample(list(range(BATCH_SIZE)), top_ks)
    assert full.dtype == torch.int32
    assert torch.equal(full, sample(list(range(BATCH_SIZE)), top_ks))
    # Alone, reordered, and next to rows with other top-k values, each row draws the same token.
    for row in range(BATCH_SIZE):
        assert sample([row], top_ks)[0] == full[row]
    reversed_rows = list(reversed(range(BATCH_SIZE)))
    assert torch.equal(sample(reversed_rows, top_ks), full.flip(0))
    if truncate:
        other_ks = top_ks.clone()
        other_ks[1:] = 512
        assert sample(list(range(BATCH_SIZE)), other_ks)[0] == full[0]


@pytest.mark.parametrize("device", DEVICES)
def test_seeded_draw_depends_on_the_batch_path(device: str) -> None:
    """The simple path hashes token IDs and the truncating path hashes sorted ranks, as in SGLang.

    A row without top-k or top-p therefore draws differently once a truncating row joins its
    batch, even though its own distribution is not truncated.
    """
    probs = _probs(13, device)[:1]
    position = torch.tensor([9], device=device)
    differs = []
    for seed in range(16):
        seeds = torch.tensor([seed], device=device)
        simple = sampling_from_probs_torch(probs, seeds, position)
        truncating = top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            torch.tensor([probs.shape[-1]], dtype=torch.int32, device=device),
            torch.ones(1, device=device),
            None,
            False,
            seeds,
            position,
        )
        assert torch.equal(simple, sampling_from_probs_torch(probs, seeds, position))
        differs.append(bool(simple != truncating))
    assert any(differs)


@pytest.mark.parametrize("device", DEVICES)
def test_seed_and_position_change_the_draw(device: str) -> None:
    """Draws from a flat distribution follow the seed and the position."""
    probs = torch.full((1, 4096), 1 / 4096, device=device)

    def draw(seed: int, position: int) -> int:
        return int(
            sampling_from_probs_torch(
                probs,
                torch.tensor([seed], device=device),
                torch.tensor([position], device=device),
            ).item()
        )

    assert draw(1234, 5) == draw(1234, 5)
    assert len({draw(seed, 5) for seed in range(8)}) > 1
    assert len({draw(1234, position) for position in range(8)}) > 1


def _req(uid: int, **params: object) -> Req:
    filler_seed = params.pop("filler_seed", None)
    return Req(
        uid,
        torch.tensor([1, 2], dtype=torch.int32),
        SamplingParams(**params),  # type: ignore[arg-type]
        filler_seed=filler_seed,  # type: ignore[arg-type]
    )


def _cpu_tensor(data: list, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, device=device)


@pytest.fixture
def cpu_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build scheduler tensors on the CPU, without pinned memory."""
    monkeypatch.setattr("loopsgl.model_executor.sample.make_device_tensor", _cpu_tensor)
    monkeypatch.setattr("loopsgl.managers.schedule_batch.make_device_tensor", _cpu_tensor)


def _prepare(reqs: list[Req], phase: str = "decode") -> ScheduleBatch:
    for req in reqs:
        req.kv.req_pool_idx = req.uid
        if req.device_len == 0:
            req.device_len = req.input_len
    batch = ScheduleBatch(reqs, phase)  # type: ignore[arg-type]
    batch.prepare(Sampler(torch.device("cpu"), VOCAB_SIZE))
    return batch


# --- greedy normalization ---
def test_temperature_zero_is_greedy_whatever_top_p() -> None:
    """As SGLang's normalize: a temperature below 1e-6 becomes top_k 1 at temperature 1."""
    for temperature in (0, 0.0, 5e-7):
        params = SamplingParams(temperature=temperature, top_p=0.95, top_k=40)
        assert (params.temperature, params.top_k, params.top_p) == (1.0, 1, 0.95)
        assert params.is_greedy
    assert not SamplingParams(temperature=1e-6, top_p=0.95).is_greedy
    assert SamplingParams(temperature=0.7, top_k=1).is_greedy
    assert not SamplingParams(temperature=0.7, top_k=-1).is_greedy
    with pytest.raises(ValueError):
        SamplingParams(temperature=-1.0).verify()


def test_temperature_zero_with_top_p_takes_the_greedy_path(cpu_tensors: None) -> None:
    """An all-greedy batch samples by argmax and draws no seeds, whatever its top_p."""
    reqs = [
        _req(0, temperature=0.0, top_p=0.95, sampling_seed=3),
        _req(1, temperature=0.0, top_p=0.5),
    ]
    args = _prepare(reqs).sampling_info
    assert args.temperatures is None and args.sampling_seeds is None
    logits = torch.randn(2, VOCAB_SIZE)
    sampler = Sampler(torch.device("cpu"), VOCAB_SIZE)
    assert torch.equal(sampler.sample(logits, args), logits.argmax(dim=-1))


def test_greedy_rows_keep_top_k_one_in_a_sampled_batch(cpu_tensors: None) -> None:
    """A greedy row next to sampled rows is sampled with top_k 1, as in SGLang."""
    args = _prepare(
        [
            _req(0, temperature=0.0, top_p=0.95),
            _req(1, temperature=0.8, top_p=0.9, sampling_seed=4, filler_seed=9),
        ]
    ).sampling_info
    assert args.temperatures is not None and args.temperatures.tolist() == pytest.approx([1.0, 0.8])
    assert args.top_k is not None and args.top_k.tolist() == [1, VOCAB_SIZE]
    assert args.top_p is not None and args.top_p.tolist() == pytest.approx([0.95, 0.9])
    # The greedy row's seed is its filler seed; it never draws.
    assert args.sampling_seeds is not None and args.sampling_seeds.tolist() == [0, 4]


def test_sampling_path_depends_on_the_batch(cpu_tensors: None) -> None:
    """A seeded row alone takes the simple path; a top-p or greedy batch-mate makes it truncate."""

    def args(*reqs: Req) -> BatchSamplingArgs:
        return _prepare(list(reqs)).sampling_info

    alone = args(_req(0, temperature=1.0, sampling_seed=1))
    assert alone.sampling_seeds is not None and alone.top_k is None and alone.top_p is None
    with_top_p = args(
        _req(0, temperature=1.0, sampling_seed=1), _req(1, temperature=1.0, top_p=0.95)
    )
    assert with_top_p.top_p is not None and with_top_p.top_k is None
    with_greedy = args(_req(0, temperature=1.0, sampling_seed=1), _req(1, temperature=0.0))
    assert with_greedy.top_k is not None and with_greedy.top_k.tolist() == [VOCAB_SIZE, 1]


# --- batch bookkeeping ---
def test_seeds_only_when_a_sampled_row_has_a_seed(cpu_tensors: None) -> None:
    """Unseeded and greedy batches keep the unseeded sampler; other rows use filler seeds."""
    cpu = torch.device("cpu")
    unseeded = [_req(0, temperature=1.0, filler_seed=5)]
    greedy = [_req(1, temperature=0.0, sampling_seed=3, filler_seed=6)]
    assert make_sampling_seeds(unseeded, cpu) is None
    assert make_sampling_seeds(greedy, cpu) is None
    seeded = [
        _req(2, temperature=1.0, sampling_seed=-3, filler_seed=7),
        *unseeded,
        *greedy,
        _req(3, temperature=1.0),
    ]
    assert make_sampling_seeds(seeded, cpu).tolist() == [-3, 5, 3, 0]  # type: ignore[union-attr]


def test_filter_and_merge_keep_seeds_aligned() -> None:
    temperatures = torch.ones(3)
    args = BatchSamplingArgs(temperatures, sampling_seeds=torch.tensor([10, 11, 12]))
    kept = args.filter_batch(
        torch.tensor([0, 2]),
        False,
        need_top_k=False,
        need_top_p=False,
        need_seeds=True,
        cpu_indices=[0, 2],
    )
    assert kept.sampling_seeds is not None and kept.sampling_seeds.tolist() == [10, 12]
    unseeded = args.filter_batch(
        torch.tensor([1]),
        False,
        need_top_k=False,
        need_top_p=False,
        need_seeds=False,
        cpu_indices=[1],
    )
    assert unseeded.sampling_seeds is None
    merged = kept.merge_batch(
        BatchSamplingArgs(torch.ones(1)), 2, 1, 100, sampling_seeds=torch.tensor([10, 12, 4])
    )
    assert merged.sampling_seeds is not None and merged.sampling_seeds.tolist() == [10, 12, 4]
    assert merged.temperatures is not None and len(merged.temperatures) == 3


def test_schedule_batch_filter_and_merge_keep_seeds_with_their_requests(
    cpu_tensors: None,
) -> None:
    """Filter, merge and the uid-sort reorder move each seed with its request; the batch drops
    back to the unseeded sampler when its last seeded sampled row leaves."""
    running = _prepare(
        [
            _req(2, temperature=1.0, sampling_seed=20, filler_seed=200),
            _req(4, temperature=1.0, filler_seed=400),
            _req(5, temperature=0.0, filler_seed=500),
        ]
    )
    assert running.sampling_info.sampling_seeds is not None
    assert running.sampling_info.sampling_seeds.tolist() == [20, 400, 500]

    running.filter_batch([1, 2])
    info = running.sampling_info
    assert [req.uid for req in running.reqs] == [4, 5]
    assert info.sampling_seeds is None
    assert info.temperatures is not None and info.top_k is not None
    assert info.top_k.tolist() == [VOCAB_SIZE, 1]

    # A returning request with a lower uid is merged, then sorted to the front.
    returning = _prepare([_req(1, temperature=1.0, sampling_seed=10, filler_seed=100)])
    running.merge_batch(returning, VOCAB_SIZE)
    info = running.sampling_info
    assert [req.uid for req in running.reqs] == [1, 4, 5]
    assert info.sampling_seeds is not None and info.sampling_seeds.tolist() == [10, 400, 500]
    assert info.temperatures is not None and info.temperatures.tolist() == [1.0, 1.0, 1.0]
    assert info.top_k is not None and info.top_k.tolist() == [VOCAB_SIZE, VOCAB_SIZE, 1]

    # An all-greedy batch merged into a sampled one keeps its rows greedy.
    greedy = _prepare([_req(3, temperature=0.0, top_p=0.9)])
    assert greedy.sampling_info.temperatures is None
    running.merge_batch(greedy, VOCAB_SIZE)
    info = running.sampling_info
    assert [req.uid for req in running.reqs] == [1, 3, 4, 5]
    assert info.top_k is not None and info.top_k.tolist() == [VOCAB_SIZE, 1, VOCAB_SIZE, 1]
    assert info.top_p is not None and info.top_p.tolist() == pytest.approx([1.0, 0.9, 1.0, 1.0])
    assert info.sampling_seeds is not None and info.sampling_seeds.tolist() == [10, 0, 400, 500]

    running.filter_batch([1, 2, 3])
    assert [req.uid for req in running.reqs] == [3, 4, 5]
    assert running.sampling_info.sampling_seeds is None


class _RecordingSampler:
    def __init__(self) -> None:
        self.positions: list[list[int]] = []

    def sample(
        self, logits: torch.Tensor, args: BatchSamplingArgs, positions: torch.Tensor | None
    ) -> torch.Tensor:
        assert positions is not None
        self.positions.append(positions.tolist())
        return logits.argmax(dim=-1)


def _hashed_positions(batch: ScheduleBatch, sampler: _RecordingSampler) -> list[int]:
    runner = SimpleNamespace(sampler=sampler)
    logits = torch.zeros(batch.size, VOCAB_SIZE)
    ModelRunner._sample_logits(runner, logits, batch.sampling_info, batch.get_forward_batch())  # type: ignore[arg-type]
    return sampler.positions[-1]


def test_hashed_position_is_the_last_token_through_decode_and_retraction(
    cpu_tensors: None,
) -> None:
    """The hashed position is seq_lens - 1: consecutive from prefill to decode, and the same after
    a retracted request is prefilled again."""
    sampler = _RecordingSampler()
    req = _req(0, temperature=1.0, sampling_seed=7, max_new_tokens=8)
    prompt_len = req.origin_input_len
    positions = []

    def step(phase: str) -> None:
        batch = _prepare([req], phase)
        positions.extend(_hashed_positions(batch, sampler))
        req.complete_one(is_middle_chunk=False)
        req.append_host(5)

    step("prefill")
    step("decode")
    step("decode")
    assert positions == [prompt_len - 1, prompt_len, prompt_len + 1]

    req.reset_for_retract()
    req.kv.req_pool_idx = None
    req.prepare_for_prefill()
    step("prefill")
    step("decode")
    assert positions[3:] == [prompt_len + 2, prompt_len + 3]


# --- sampler dispatch (CUDA) ---
ROWS = 4096
# top_k 2 and top_p 0.6 keep {0, 1} jointly, as SGLang samples; top-k first would renormalize to
# [0.625, 0.375] and keep only {0}.
JOINT_PROBS = [0.5, 0.3, 0.1, 0.1]


def _dispatch(
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    seeded: bool,
    probs: list[float] = JOINT_PROBS,
) -> set[int]:
    device = torch.device("cuda")
    logits = torch.tensor(probs, device=device).log().repeat(ROWS, 1)
    args = BatchSamplingArgs(
        torch.full((ROWS,), temperature, device=device),
        top_k=(
            None if top_k is None else torch.full((ROWS,), top_k, dtype=torch.int32, device=device)
        ),
        top_p=None if top_p is None else torch.full((ROWS,), top_p, device=device),
        sampling_seeds=torch.arange(ROWS, device=device) if seeded else None,
    )
    positions = torch.zeros(ROWS, dtype=torch.int64, device=device) if seeded else None
    tokens = Sampler(device, len(probs)).sample(logits, args, positions)
    if seeded:
        assert torch.equal(tokens, Sampler(device, len(probs)).sample(logits, args, positions))
    return set(tokens.tolist())


@pytest.mark.cuda
@pytest.mark.parametrize("seeded", [False, True])
def test_top_k_and_top_p_filter_jointly(seeded: bool) -> None:
    assert _dispatch(1.0, 2, 0.6, seeded) == {0, 1}


@pytest.mark.cuda
@pytest.mark.parametrize("seeded", [False, True])
def test_top_k_or_top_p_alone(seeded: bool) -> None:
    # Distinct probabilities: FlashInfer's top-k keeps every token tied at the cutoff.
    assert _dispatch(1.0, 3, None, seeded, probs=[0.4, 0.3, 0.2, 0.1]) == {0, 1, 2}
    assert _dispatch(1.0, None, 0.4, seeded) == {0}
    assert _dispatch(1.0, None, None, seeded) == {0, 1, 2, 3}


@pytest.mark.cuda
@pytest.mark.parametrize("seeded", [False, True])
def test_greedy_row_in_a_sampled_batch_takes_the_argmax(seeded: bool) -> None:
    """A top_k of 1 at temperature 1, as normalize gives temperature 0, keeps only the argmax."""
    assert _dispatch(1.0, 1, 0.95, seeded, probs=[0.3, 0.4, 0.2, 0.1]) == {1}


def test_top_k_above_vocab_size_is_clamped() -> None:
    """Values of top_k above vocab_size (including >= 2**31) clamp to vocab_size without overflow."""
    sampler = Sampler(torch.device("cpu"), vocab_size=64)
    for k in (65, 2**32):
        _, clamped_k, _ = sampler.get_filters(SamplingParams(temperature=1.0, top_k=k))
        assert clamped_k == 64
