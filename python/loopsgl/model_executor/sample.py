from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, List, Sequence

import torch

from loopsgl.env import ENV
from loopsgl.kernel.murmur_hash import murmur_hash32
from loopsgl.layers.logits_processor import LogitsMetadata, LogitsProcessorOutput
from loopsgl.layers.logprob_processor import compute_token_logprobs
from loopsgl.utils import is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from loopsgl.core import Req, SamplingParams
    from loopsgl.managers.schedule_batch import ScheduleBatch


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    # [bs] int64 seeds, or None to sample unseeded.
    sampling_seeds: torch.Tensor | None = None
    return_logprob: tuple[bool, ...] | None = None
    top_logprobs_nums: tuple[int, ...] | None = None
    trace_decode_token_ids: tuple[list[int] | None, ...] | None = None
    forced_token_ids: torch.Tensor | None = None
    logits_metadata: LogitsMetadata | None = None

    @property
    def needs_logprobs_or_trace(self) -> bool:
        return self.return_logprob is not None or self.trace_decode_token_ids is not None

    def snapshot(self, metadata: LogitsMetadata, device: torch.device) -> BatchSamplingArgs:
        targets = None
        if self.trace_decode_token_ids is not None:
            values = []
            for trace, position, prompt_len in zip(
                self.trace_decode_token_ids, metadata.output_positions_cpu, metadata.prompt_lens_cpu
            ):
                index = position - prompt_len
                values.append(trace[index] if trace is not None and 0 <= index < len(trace) else -1)
            targets = make_device_tensor(values, torch.int32, device)
        return replace(self, forced_token_ids=targets, logits_metadata=metadata)

    def filter_batch(
        self,
        indices: torch.Tensor,
        all_greedy: bool,
        *,
        need_top_k: bool,
        need_top_p: bool,
        need_seeds: bool = False,
        cpu_indices: list[int] | None = None,
    ) -> BatchSamplingArgs:
        flags = (
            tuple(self.return_logprob[i] for i in cpu_indices)
            if self.return_logprob is not None
            else None
        )
        if flags is not None and not any(flags):
            flags = None
        counts = (
            tuple(self.top_logprobs_nums[i] for i in cpu_indices) if flags is not None else None
        )
        traces = (
            tuple(self.trace_decode_token_ids[i] for i in cpu_indices)
            if self.trace_decode_token_ids is not None
            else None
        )
        if traces is not None and all(trace is None for trace in traces):
            traces = None
        return BatchSamplingArgs(
            (
                self.temperatures[indices]
                if self.temperatures is not None and not all_greedy
                else None
            ),
            self.top_k[indices] if self.top_k is not None and need_top_k else None,
            self.top_p[indices] if self.top_p is not None and need_top_p else None,
            sampling_seeds=(
                self.sampling_seeds[indices]
                if self.sampling_seeds is not None and need_seeds and not all_greedy
                else None
            ),
            return_logprob=flags,
            top_logprobs_nums=counts,
            trace_decode_token_ids=traces,
        )

    def merge_batch(
        self,
        other: BatchSamplingArgs,
        size: int,
        other_size: int,
        vocab_size: int,
        sampling_seeds: torch.Tensor | None = None,
    ) -> BatchSamplingArgs:
        """Concatenate two batches' arguments; the merged rows' seeds come from their requests."""

        def merge(
            left: torch.Tensor | None, right: torch.Tensor | None, default: int | float
        ) -> torch.Tensor | None:
            if left is None and right is None:
                return None
            template = left if left is not None else right
            assert template is not None
            if left is None:
                left = template.new_full((size,), default)
            if right is None:
                right = template.new_full((other_size,), default)
            return torch.cat([left, right])

        def merge_rows(left: tuple | None, right: tuple | None, default: object) -> tuple | None:
            if left is None and right is None:
                return None
            return (left if left is not None else (default,) * size) + (
                right if right is not None else (default,) * other_size
            )

        temperatures = merge(self.temperatures, other.temperatures, 1.0)
        left_top_k, right_top_k = self.top_k, other.top_k
        if temperatures is not None:
            # The rows of an all-greedy side keep their top_k of 1 in the sampled batch.
            if self.temperatures is None:
                left_top_k = temperatures.new_ones((size,), dtype=torch.int32)
            if other.temperatures is None:
                right_top_k = temperatures.new_ones((other_size,), dtype=torch.int32)
        return BatchSamplingArgs(
            temperatures,
            merge(left_top_k, right_top_k, vocab_size),
            merge(self.top_p, other.top_p, 1.0),
            sampling_seeds=sampling_seeds,
            return_logprob=merge_rows(self.return_logprob, other.return_logprob, False),
            top_logprobs_nums=merge_rows(self.top_logprobs_nums, other.top_logprobs_nums, 0),
            trace_decode_token_ids=merge_rows(
                self.trace_decode_token_ids, other.trace_decode_token_ids, None
            ),
        )


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


# Adapted from SGLang main (commit 833eee7): _seed and _any_row_with_seed in
# python/sglang/srt/sampling/sampling_params_pool.py.
# Removed features: deterministic inference, which seeds every row, and speculative decoding.
def make_sampling_seeds(reqs: Sequence[Req], device: torch.device) -> torch.Tensor | None:
    """Each row's seed when some row samples with its request's own seed, else None.

    A greedy row never draws, so its seed does not count. A row without a seed samples
    with its request's filler seed, so it stays random.
    """
    if not any(
        req.sampling_params.sampling_seed is not None and not req.sampling_params.is_greedy
        for req in reqs
    ):
        return None
    seeds = []
    for req in reqs:
        seed = req.sampling_params.sampling_seed
        if seed is None:
            # A request built outside the tokenizer manager has no filler seed.
            seed = req.filler_seed or 0
        seeds.append(seed)
    return make_device_tensor(seeds, torch.int64, device)


# Adapted from SGLang main (commit 833eee7): python/sglang/srt/layers/sampler.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: returning filtered probabilities and the max_top_k partial sort, which
# loopsgl does not use. Global context: loopsgl's top-k disables a row with the vocabulary size.
def top_k_top_p_min_p_filter_sorted_probs_torch(
    probs_sort: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor | None,
    need_min_p_sampling: bool,
) -> None:
    """Zero, in place, the entries of descending-sorted ``probs_sort`` that
    top-k, top-p, and min-p remove."""
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[
        torch.arange(0, probs_sort.shape[-1], device=probs_sort.device).view(1, -1)
        >= top_ks.view(-1, 1)
    ] = 0.0
    # In-place: the top-k zeroing above means ``probs_sum`` now holds the prefix
    # sum, i.e. exactly the operand the subtraction below used to allocate.
    probs_sum.sub_(probs_sort)
    probs_sort[probs_sum > top_ps.view(-1, 1)] = 0.0
    del probs_sum

    if need_min_p_sampling:
        assert min_ps is not None
        min_p_thresholds = probs_sort[:, 0] * min_ps
        probs_sort[probs_sort < min_p_thresholds.view(-1, 1)] = 0.0


def top_k_top_p_min_p_sampling_from_probs_torch(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor | None,
    need_min_p_sampling: bool,
    sampling_seeds: torch.Tensor | None,
    positions: torch.Tensor,
) -> torch.Tensor:
    """
    A top-k, top-p and min-p sampling implementation with native pytorch operations.
    When sampling_seeds is not None, it samples each row with its seed.
    """
    # The seeded path keeps the full sort because the order of tied probabilities
    # may depend on k, which is a batch-wide value, and a seeded draw must not depend
    # on the batch composition.
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    top_k_top_p_min_p_filter_sorted_probs_torch(
        probs_sort, top_ks, top_ps, min_ps, need_min_p_sampling
    )

    if sampling_seeds is None:
        sampled_index = torch.multinomial(probs_sort, num_samples=1)
    else:
        # NOTE: when using top-k/top-p/min-p sampling, we need to modify probs before we
        # apply log to get logprobs. Therefore, we cannot use log_softmax directly.
        # For now, we use log to the modified probs to get logprobs, but for numerical
        # stability, we'd better come up with a solution to use log_softmax.
        logprobs = probs_sort.to(torch.float64)
        del probs_sort
        logprobs.log_()
        sampled_index = multinomial_with_seed(logprobs, sampling_seeds, positions)

    # Gather first: converting the whole [B, V] permutation to int32 only to read
    # one column per row would allocate a full vocabulary for nothing.
    return torch.gather(probs_idx, dim=1, index=sampled_index).view(-1).to(torch.int32)


@torch.compile(dynamic=True)
def multinomial_with_seed(
    logprobs: torch.Tensor, seed: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """
    Samples n elements from an input tensor `inputs` of shape (n, m) using
    a unique random seed for each row. This is a deterministic batched alternative to
    `torch.multinomial`.

    Args:
        inputs: A float tensor of shape (n, m) representing n categorical
                distributions with m categories each. The values are treated
                as weights and do not need to sum to 1.
        seed:   An integer tensor of shape (n,) containing the random seed
                for each corresponding row in `inputs`.
        positions: The positions of the tokens in the sequence. Used for deterministic sampling
                to get the unique seed for each position.

    Returns:
        A tensor of shape (n,) where the i-th element is an index sampled
        from the distribution in `inputs[i]` using `seed[i]`.
    """
    n, m = logprobs.shape
    seed = seed.to(torch.uint64)
    col_indices = torch.arange(m, device=logprobs.device)
    hashed = murmur_hash32(seed, positions, col_indices)

    # NOTE (sehoon): it is critical to keep gumbel noise calculation in float64 to avoid numerical instability.
    # keeping logprobs in float64 is less critical, but we found it's still safer to keep it in float64.
    x = hashed.to(torch.float64) / torch.iinfo(torch.uint32).max

    # x is a uniform sample in [0, 1]. get gumbel noise from it.
    # which is equivalent to -log(-log(x))
    # keep everything in in-place operations to avoid unnecessary memory allocations.
    # clamp both ends: x == 1 gives gumbel +inf (NaN at -inf logprobs); the cap is
    # the hash spacing so that bucket matches its neighbor instead of dominating
    x.log_().clamp_(min=torch.finfo(x.dtype).min, max=-(2.0**-32)).neg_()
    x.log_().neg_()  # -log(-log(x)) == gumbel noise

    # add gumbel noise to logprobs
    x.add_(logprobs.to(torch.float64))

    return torch.argmax(x, dim=1, keepdim=True)


def sampling_from_probs_torch(
    probs: torch.Tensor,
    sampling_seeds: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """A sampling implementation with native pytorch operations, without
    top-k, top-p, or min-p filtering.

    Removed features: SGLang's Gumbel-max option for unseeded rows.
    """
    if sampling_seeds is None:
        sampled_index = torch.multinomial(probs, num_samples=1)
    else:
        # Deterministic sampling: convert probs to logprobs and use gumbel trick
        sampled_index = multinomial_with_seed(torch.log(probs), sampling_seeds, positions)
    batch_next_token_ids = sampled_index.view(-1).to(torch.int32)
    return batch_next_token_ids


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
) -> torch.Tensor:
    import flashinfer.sampling as sampling

    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    # As SGLang: top-k and top-p filter the same distribution jointly.
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p, filter_apply_order="joint")


def sample_with_random(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    random: torch.Tensor,
) -> torch.Tensor:
    """Sample like sample_impl, with one random integer below 2**31 for each row."""
    import flashinfer.sampling as sampling

    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    # Match sample_impl's joint top-k and top-p support before cumulative sampling.
    keep = (sampling.top_k_renorm_probs(probs, top_k) > 0) & (
        sampling.top_p_renorm_probs(probs, top_p) > 0
    )
    probs = probs.masked_fill(~keep, 0.0)
    # Integer sums are exact, so that the search never returns a token of zero probability.
    cumulative = (probs * 2**31).long().cumsum(dim=-1)
    targets = random.long().unsqueeze(-1) * cumulative[:, -1:] // 2**31
    return torch.searchsorted(cumulative, targets, right=True).squeeze(-1)


@functools.cache
def _get_argmax_jit() -> Any:
    try:
        from sglang.kernels.ops.sampling import argmax_jit

        return argmax_jit
    except ImportError:
        return None


def argmax(logits: torch.Tensor) -> torch.Tensor:
    """Row-wise int32 argmax; a value tie takes the lowest index, as in torch.argmax."""
    if logits.is_cuda:
        argmax_jit = _get_argmax_jit()
        if argmax_jit is not None and argmax_jit.can_argmax(logits):
            return argmax_jit.argmax(logits, index_dtype=torch.int32)
    return torch.argmax(logits, dim=-1).to(torch.int32)


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int

    def get_filters(self, params: SamplingParams) -> tuple[float, int, float]:
        """Return the temperature, top-k, and top-p of a request."""
        # A greedy row keeps its top_k of 1 in a sampled batch, as in SGLang, so the
        # sampler takes its argmax whatever its temperature and top_p.
        return (
            params.temperature,
            min(params.top_k, self.vocab_size) if params.top_k >= 1 else self.vocab_size,
            params.top_p,
        )

    def prepare(self, batch: ScheduleBatch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        ts, top_ks, top_ps = zip(*map(self.get_filters, params))
        temperatures = (
            None
            if all(p.is_greedy for p in params)
            else make_device_tensor(ts, torch.float32, self.device)
        )
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        result = BatchSamplingArgs(
            temperatures,
            top_k=top_k,
            top_p=top_p,
            sampling_seeds=(
                make_sampling_seeds(batch.reqs, self.device) if temperatures is not None else None
            ),
        )
        if any(req.return_logprob for req in batch.reqs):
            result.return_logprob = tuple(req.return_logprob for req in batch.reqs)
            result.top_logprobs_nums = tuple(req.top_logprobs_num for req in batch.reqs)
        if any(p.trace_decode_token_ids is not None for p in params):
            result.trace_decode_token_ids = tuple(p.trace_decode_token_ids for p in params)
        return result

    @nvtx_annotate("Sampler")
    def sample(
        self,
        logits: torch.Tensor,
        args: BatchSamplingArgs,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample one token per row; seeded rows hash (seed, position) for their draws.

        ``positions`` holds each row's position of the token whose logits are sampled, and is
        required when ``args.sampling_seeds`` is set.
        """
        with torch.cuda.nvtx.range("Sampler"):
            if args.temperatures is None:  # greedy sampling
                return argmax(logits)
            if args.sampling_seeds is not None:
                assert positions is not None
                return self._sample_seeded(logits.float(), args, positions)
            return sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p)

    def _sample_seeded(
        self, logits: torch.Tensor, args: BatchSamplingArgs, positions: torch.Tensor
    ) -> torch.Tensor:
        """Adapted from SGLang main (commit 833eee7): Sampler.forward and _sample_from_probs in
        python/sglang/srt/layers/sampler.py.

        Seeded draws must not depend on the row's batch slot; FlashInfer's seeds do,
        the torch sampler's hash of (seed, position) does not.
        Removed features: min-p filtering, which loopsgl's sampler does not have.
        """
        import flashinfer.sampling as sampling

        assert args.temperatures is not None and args.sampling_seeds is not None
        # Temperature fused; as in SGLang's sampler_softmax.
        probs = sampling.softmax(logits, args.temperatures, enable_pdl=is_sm90_supported())
        if args.top_k is None and args.top_p is None:
            return sampling_from_probs_torch(
                probs, sampling_seeds=args.sampling_seeds, positions=positions
            )
        top_ks = (
            args.top_k
            if args.top_k is not None
            else torch.full_like(args.sampling_seeds, self.vocab_size, dtype=torch.int32)
        )
        top_ps = (
            args.top_p
            if args.top_p is not None
            else torch.ones_like(args.sampling_seeds, dtype=torch.float32)
        )
        return top_k_top_p_min_p_sampling_from_probs_torch(
            probs, top_ks, top_ps, None, False, args.sampling_seeds, positions
        )

    def compute_logprobs(
        self,
        logits: torch.Tensor,
        tokens: torch.Tensor,
        args: BatchSamplingArgs,
        output: LogitsProcessorOutput | None = None,
    ) -> LogitsProcessorOutput | None:
        """Fill compact output scores.

        As in SGLang, the scores of a sampled batch include the temperature but not top-k and
        top-p, unless RETURN_ORIGINAL_LOGPROB is set.
        """
        if args.return_logprob is None:
            return output
        metadata = args.logits_metadata
        assert metadata is not None
        if output is None:
            output = LogitsProcessorOutput()
        rows = [
            i
            for i, enabled in enumerate(metadata.return_logprob_rows_cpu)
            if enabled and metadata.output_positions_cpu[i] >= 0
        ]
        if not rows:
            return output
        indices = torch.tensor(rows, dtype=torch.int64, pin_memory=logits.is_cuda).to(
            logits.device, non_blocking=True
        )
        top_count = max(metadata.top_logprobs_nums[i] for i in rows)
        scored_logits = logits[indices]
        if args.temperatures is not None and not ENV.RETURN_ORIGINAL_LOGPROB:
            scored_logits = scored_logits.float() / args.temperatures[indices][:, None]
        scores, values, token_ids = compute_token_logprobs(
            scored_logits, tokens[indices], top_count
        )
        output.next_token_logprobs = logits.new_zeros(logits.shape[0], dtype=torch.float32)
        output.next_token_logprobs[indices] = scores
        if values is not None:
            output.next_token_top_logprobs_val = values.new_zeros((logits.shape[0], top_count))
            output.next_token_top_logprobs_idx = token_ids.new_zeros((logits.shape[0], top_count))
            output.next_token_top_logprobs_val[indices] = values
            output.next_token_top_logprobs_idx[indices] = token_ids
        return output
