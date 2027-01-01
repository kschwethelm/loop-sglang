# Adapted from SGLang v1.0.1: python/sglang/srt/models/inkling_common/inkling2_moe.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Kernels: the experts run on SGLang's Marlin path for SM90 GPUs, which are the only ones supported.
# Parallelism: --tensor-parallel-size splits the experts among the GPUs, as SGLang's --ep-size does,
# since the activation scales of NVFP4 cover an expert's full input width.
# Removed features: SM100, SM120 and ROCm kernels, the multicast all-reduce, unquantized experts,
# weight reloads, and the grouped GEMM that dequantizes experts to BF16, whose 512 MiB limit rules
# out the supported checkpoints.

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import torch
from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
from sglang.kernels.ops.gemm.inkling2_linear import (
    linear,
    linear_k_group_partials,
    uses_k_groups,
)
from sglang.kernels.ops.moe.inkling2_route import ROUTE_MAX_IDS, route_metadata, route_topk
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata
from torch import nn

from loopsgl.distributed import divide, get_tp_info, tensor_model_parallel_all_reduce
from loopsgl.utils import add_prefix

from .sharding import shard_on_load

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from loopsgl.layers.quantization import Inkling2QuantConfig

# Expert output rows that RoutedOutput can hold; decode batches are far smaller.
_MAX_ROUTED_TOKENS = 1 << 17


class RoutedOutput(NamedTuple):
    """Expert output that the consumer combines: top_k rows per token, in the order that src2dst
    maps to. top_k 0: rows are already combined per token (src2dst None)."""

    rows: torch.Tensor
    src2dst: torch.Tensor | None
    top_k: int


class Inkling2Gate(nn.Module):
    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__()
        self.topk = config.num_experts_per_tok
        if self.topk != 8:
            raise ValueError(f"Inkling2 routing requires 8 experts per token, got {self.topk}")
        self.route_scale = config.route_scale
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.hidden_size), requires_grad=False
        )
        self.bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer("_one", torch.ones((), dtype=torch.float32), persistent=False)

    def partials(self, x: torch.Tensor) -> torch.Tensor:
        """FP32 router split-K partials, [groups, tokens, experts]."""
        if uses_k_groups(x, self.weight):
            return linear_k_group_partials(x.contiguous(), self.weight)
        return linear(x, self.weight, out_dtype=torch.float32)[None]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the FP32 weights and the ids of each token's experts."""
        _, ids, weights = route_topk(
            self.partials(x), self.bias, self.topk, self.route_scale, self._one
        )
        return weights, ids


def warm_up_routing(num_experts: int, num_local: int, device: torch.device) -> None:
    """Run SGLang's routing kernels once in every form that serving needs.

    The largest size raises the shared-memory limit of route_metadata. The kernel raises its limit
    only when its dynamic shared memory exceeds 48 KiB, although static shared memory counts as well.
    Without a larger call before it, a forward over exactly 300 tokens with 128 experts fails with
    "invalid argument".
    """
    ids = torch.zeros(ROUTE_MAX_IDS, dtype=torch.int32, device=device)
    route_metadata(ids, ids.float(), 0, num_local, num_experts)
    # Triton builds a variant of the Marlin routing for each block size, and for row and block counts
    # that are multiples of 16. Loading one while serving takes 0.3 s, and compiling it seconds.
    counts = torch.zeros(num_local + 1, dtype=torch.int32, device=device)
    for block_size in (8, 16, 32, 64):
        for extra in (-8, 0, 8, 16):
            rows = 16 * block_size + extra
            marlin_sm90.route(counts[:-1], counts, rows, rows, counts, block_size)


class Inkling2Experts(nn.Module):
    """NVFP4 or MXFP8 experts, which quantize their activations in the same format."""

    def __init__(
        self, config: PretrainedConfig, checkpoint_prefix: str, quant_config: Inkling2QuantConfig
    ) -> None:
        super().__init__()
        self.num_global_experts = config.n_routed_experts
        # The experts of this rank are [start, start + num_experts).
        self.num_experts = divide(self.num_global_experts, get_tp_info().size)
        self.start = get_tp_info().rank * self.num_experts
        hidden, intermediate = config.hidden_size, config.moe_intermediate_size
        nvfp4 = []
        for name, shape in (
            ("w13", (self.num_experts, 2 * intermediate, hidden)),
            ("w2", (self.num_experts, hidden, intermediate)),
        ):
            weight_name = checkpoint_prefix + name + "_weight"
            if not quant_config.quantizes_input(weight_name):
                raise ValueError(f"Inkling2 experts must be quantized: {weight_name}")
            nvfp4.append(weight_name in quant_config.nvfp4_weights)
            self._create_weights(name, shape, nvfp4[-1])
        if nvfp4[0] != nvfp4[1]:
            raise ValueError(f"Mixed expert precisions are not supported: {checkpoint_prefix}")
        self.nvfp4 = nvfp4[0]
        self.caps = (config.mlp_gate_softcap, config.mlp_up_softcap)
        self.output_sizes = {"w13": 2 * intermediate, "w2": hidden}
        # Marlin (weight, scales, global scale) of w13 and w2, filled by repack_for_marlin.
        self._marlin: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
        # The identity src2dst of combined decode rows.
        self._identity: torch.Tensor | None = None

    def _create_weights(self, name: str, shape: tuple[int, int, int], nvfp4: bool) -> None:
        experts, rows, width = shape
        block_size = 16 if nvfp4 else 32
        assert width % block_size == 0

        def register(suffix: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            self.register_parameter(f"{name}_{suffix}", param)
            if suffix != "outer_scale_denominator":
                shard_on_load(param, dim=0)

        if nvfp4:
            register("weight", (experts, rows, width // 2), torch.uint8)
            register("scale", (experts, rows, width // block_size), torch.float8_e4m3fn)
            register("amax", (experts,), torch.float32)
            register("outer_scale_denominator", (1,), torch.float32)
        else:
            register("weight", shape, torch.float8_e4m3fn)
            register("scale", (experts, rows, width // block_size), torch.uint8)

    def repack_for_marlin(self) -> None:
        """Move the loaded weights and block scales into Marlin's layout and free the originals."""
        repack = marlin_sm90.repack if self.nvfp4 else marlin_sm90.repack_mxfp8
        for name in ("w13", "w2"):
            weight, scale = getattr(self, name + "_weight"), getattr(self, name + "_scale")
            self._marlin[name] = repack(weight.data, scale.data)
            weight.data = weight.data.new_empty((self.num_experts, 0, 0))
            scale.data = scale.data.new_empty((self.num_experts, 0, 0))
        self._identity = torch.arange(_MAX_ROUTED_TOKENS, dtype=torch.int32, device=weight.device)

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, combine: bool = True
    ) -> torch.Tensor | RoutedOutput:
        """Marlin experts on rows in source (token, top-k) order: Marlin
        gathers token rows itself, so tokens are quantized once and never reordered."""
        tokens, top_k = ids.shape
        flat = ids.contiguous().flatten().to(torch.int32)
        gammas = weights.contiguous().flatten()
        if marlin_sm90.uses_decode_compact(
            self._marlin["w13"],
            self._marlin["w2"],
            tokens,
            self.num_experts,
            top_k,
            x.shape[1],
            self.output_sizes["w13"],
            self.output_sizes["w2"],
        ):
            partial_fn = self._forward_decode_compact(x, gammas, flat, top_k)
        else:
            partial_fn = self._forward_source(x, gammas, flat, tokens, top_k)
        combined = partial_fn(
            out=torch.empty((tokens, self.output_sizes["w2"]), dtype=torch.float32, device=x.device)
        )
        combined = tensor_model_parallel_all_reduce(combined)
        if not combine:
            assert self._identity is not None
            return RoutedOutput(combined, self._identity[:tokens], 1)
        return combined.to(x.dtype)

    def _quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fake-quantize the input rows and return them with their NVFP4 maxima."""
        if self.nvfp4:
            return marlin_sm90.fake_quantize_sm90(x.contiguous(), nvfp4=True)
        return marlin_sm90.fake_quantize_sm90(x.contiguous(), nvfp4=False), None

    def _output_scales(
        self, hidden_amax: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.nvfp4:
            return hidden_amax, self.w2_amax, self.w2_outer_scale_denominator
        return None, None, None

    def _forward_decode_compact(
        self, x: torch.Tensor, gammas: torch.Tensor, flat: torch.Tensor, top_k: int
    ) -> Callable[..., torch.Tensor]:
        """Hopper compact decode/low-M Marlin MoE pipeline: single-pass CUDA
        fake-quantize, 1-CTA local counting sort + 16-row m_block scheduler,
        direct Marlin->MMA persistent GEMMs without Stream-K/C_tmp/smem weight
        staging, single-pass compact SwiGLU+quant, and CUDA top-k partial
        reduction. Zero D2H sync for full CUDA graph capture and replay."""
        n, num_local = flat.numel(), self.num_experts
        xq, x_amax = self._quantize_input(x)
        meta = marlin_sm90.decode_route(flat, gammas, self.start, num_local)
        offsets, dst2src, src2dst, expert, gamma, *_ = meta
        gemm = partial(marlin_sm90.decode_gemm, meta=meta, n_rows=n)
        acc = gemm(
            xq, self._marlin["w13"], self.output_sizes["w13"], input_sorted=False, top_k=top_k
        )
        del xq
        hidden_amax = None
        if self.nvfp4:
            hidden, hidden_amax = marlin_sm90.swiglu_fake_quantize_compact(
                acc,
                dst2src,
                expert,
                gamma,
                offsets,
                (x_amax, self.w13_amax, self.w13_outer_scale_denominator),
                num_local,
                top_k,
                self.caps,
            )
        else:
            hidden = marlin_sm90.swiglu_fake_quantize_compact_mxfp8(
                acc, gamma, offsets, num_local, self.caps
            )
        del acc
        down = gemm(hidden, self._marlin["w2"], self.output_sizes["w2"], input_sorted=True, top_k=1)
        return partial(
            marlin_sm90.sorted_partial,
            down,
            flat,
            src2dst,
            self._output_scales(hidden_amax),
            self.start,
            num_local,
            top_k,
        )

    def _forward_source(
        self,
        x: torch.Tensor,
        gammas: torch.Tensor,
        flat: torch.Tensor,
        tokens: int,
        top_k: int,
    ) -> Callable[..., torch.Tensor]:
        n, start, num_local = flat.numel(), self.start, self.num_experts
        if n <= ROUTE_MAX_IDS:
            _, dst2src, _, counts, offsets, *_ = route_metadata(
                flat, gammas, start, num_local, self.num_global_experts
            )
        else:
            sorted_ids, permutation = torch.sort(flat.to(torch.int16), stable=True)
            counts, offsets, _, _ = compute_grouped_gemm_metadata(
                sorted_ids, self.num_global_experts, block_size_m=128
            )
            counts = counts[start : start + num_local]
            offsets = offsets[start : start + num_local + 1]
            dst2src = permutation.to(torch.int32)
        if marlin_sm90.uses_gemv(self._marlin["w13"], tokens, num_local):
            matmul = partial(marlin_sm90.gemv, metadata=(counts, offsets, dst2src), tokens=tokens)
        else:
            routing = marlin_sm90.route(counts, offsets, n, tokens, dst2src)
            matmul = partial(marlin_sm90.gemm, routing=routing)
        xq, x_amax = self._quantize_input(x)
        acc = matmul(xq, self._marlin["w13"], self.output_sizes["w13"], top_k=top_k)
        del xq
        hidden_amax = None
        if self.nvfp4:
            hidden, hidden_amax = marlin_sm90.swiglu_fake_quantize(
                acc,
                flat,
                gammas,
                (x_amax, self.w13_amax, self.w13_outer_scale_denominator),
                start,
                num_local,
                top_k,
                self.caps,
            )
        else:
            hidden = marlin_sm90.swiglu_fake_quantize_mxfp8(
                acc, flat, gammas, start, num_local, self.caps
            )
        del acc
        down = matmul(hidden, self._marlin["w2"], self.output_sizes["w2"], top_k=1)
        return partial(
            marlin_sm90.source_partial,
            down,
            flat,
            self._output_scales(hidden_amax),
            start,
            num_local,
            top_k,
        )


class Inkling2MoE(nn.Module):
    def __init__(
        self, config: PretrainedConfig, quant_config: Inkling2QuantConfig, prefix: str = ""
    ) -> None:
        super().__init__()
        self.gate = Inkling2Gate(config)
        self.experts = Inkling2Experts(config, add_prefix("experts.", prefix), quant_config)

    def forward(self, x: torch.Tensor, combine: bool = True) -> torch.Tensor | RoutedOutput:
        """combine=False returns a RoutedOutput instead of the combined output."""
        weights, ids = self.gate(x)
        return self.experts(x, weights, ids, combine=combine)
