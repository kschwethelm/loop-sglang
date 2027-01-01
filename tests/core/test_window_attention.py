from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Callable

import pytest
import torch
import torch.nn.functional as F
from loopsgl import core
from loopsgl.attention import create_attention_backend, selector
from loopsgl.core import Context, ForwardBatch
from loopsgl.distributed import DistributedInfo, info
from loopsgl.kvcache.mha_pool import MHAKVCache

# Dory's attention shape: 16 query heads share 4 KV heads of 256 dimensions.
HEADS, KV_HEADS, DIM = 16, 4, 256
GRAPH_BS = 4
DECODE_STEPS = 4

# (request, first new position, end position)
Spans = list[tuple[int, int, int]]


class _Requests:
    """Run a windowed layer and a full-attention layer on the same requests and KV cache."""

    def __init__(self, backend: str, window: int, monkeypatch: pytest.MonkeyPatch) -> None:
        self.layer_windows = (window, -1)
        # Lengths on both sides of the window, plus requests that never reach it.
        self.lengths = [window + 40, window + 3, 8, 3]
        self.device = torch.device("cuda")
        self.max_len = max(self.lengths)
        self.ctx = Context(page_size=1)
        monkeypatch.setattr(info, "_TP_INFO", DistributedInfo(0, 1))
        monkeypatch.setattr(core, "_GLOBAL_CTX", self.ctx)
        num_reqs = len(self.lengths)
        slots = 1 + num_reqs * self.max_len
        self.ctx.kv_cache = MHAKVCache(KV_HEADS, 2, DIM, slots, 1, torch.bfloat16, self.device)
        # Slot 0 and the last page-table row belong to graph padding.
        table = torch.zeros((num_reqs + 1, self.max_len), dtype=torch.int32, device=self.device)
        table[:num_reqs] = torch.arange(1, slots, device=self.device).view(num_reqs, -1)
        self.ctx.page_table = table
        self.backend = create_attention_backend(
            backend,
            SimpleNamespace(
                head_dim=DIM,
                num_qo_heads=HEADS,
                num_kv_heads=KV_HEADS,
                sliding_window_size=window,
                has_relative_attention=False,
            ),
        )
        self._make_data(window)

    def _make_data(self, window: int) -> None:
        generator = torch.Generator(device=self.device).manual_seed(0)

        def rand(length: int, heads: int) -> torch.Tensor:
            shape = (length, heads, DIM)
            return torch.randn(shape, device=self.device, generator=generator)

        self.q, self.k, self.v = [], [], []
        for layer in range(2):
            qs, ks, vs = [], [], []
            for length in self.lengths:
                k = F.normalize(rand(length, KV_HEADS), dim=-1)
                q = rand(length, HEADS)
                if layer == 0:
                    # Each query points at its oldest visible key and at the first hidden one,
                    # so a window that is off by one in either direction changes the output.
                    position = torch.arange(length, device=self.device)
                    visible = k[(position - window).clamp_min(0)]
                    hidden = k[(position - window - 1).clamp_min(0)]
                    target = visible + hidden * (position > window)[:, None, None]
                    q = 400 * target.repeat_interleave(HEADS // KV_HEADS, dim=1) + 0.1 * q
                else:
                    q, k = 4 * q, 4 * k
                qs.append(q.bfloat16())
                ks.append(k.bfloat16())
                vs.append(rand(length, KV_HEADS).bfloat16())
            self.q.append(qs)
            self.k.append(ks)
            self.v.append(vs)

    def batch(self, phase: str, spans: Spans, padded_size: int | None = None) -> ForwardBatch:
        padding = 0 if padded_size is None else padded_size - len(spans)
        requests = [request for request, _, _ in spans] + [len(self.lengths)] * padding
        seq_lens = [end for _, _, end in spans] + [1] * padding
        extend_lens = [end - start for _, start, end in spans] + [1] * padding

        def tensor(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int32, device=self.device)

        batch = ForwardBatch(
            size=len(spans),
            phase=phase,
            req_pool_indices=tensor(requests),
            seq_lens=tensor(seq_lens),
            extend_lens=tensor(extend_lens),
            seq_lens_cpu=tuple(seq_lens),
            extend_lens_cpu=tuple(extend_lens),
        )
        out_loc = [self.ctx.page_table[request, start:end] for request, start, end in spans]
        batch.out_loc = torch.cat([*out_loc, tensor([0] * padding)])
        return batch

    def inputs(self, layer: int, spans: Spans, padding: int = 0) -> list[torch.Tensor]:
        tensors = []
        for data, heads in ((self.q, HEADS), (self.k, KV_HEADS), (self.v, KV_HEADS)):
            parts = [data[layer][request][start:end] for request, start, end in spans]
            parts.append(parts[0].new_zeros((padding, heads, DIM)))
            tensors.append(torch.cat(parts))
        q, k, v = tensors
        return [q, k.flatten(1), v.flatten(1)]

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, batch):
        return self.backend.forward(
            q, k, v, layer, batch, sliding_window_size=self.layer_windows[layer]
        )

    def reference(self, layer: int, spans: Spans) -> torch.Tensor:
        window = self.layer_windows[layer]
        outputs = []
        for request, start, end in spans:
            q = self.q[layer][request][start:end].float().transpose(0, 1)
            k, v = (
                data[layer][request][:end]
                .float()
                .repeat_interleave(HEADS // KV_HEADS, dim=1)
                .transpose(0, 1)
                for data in (self.k, self.v)
            )
            query_position = torch.arange(start, end, device=self.device)[:, None]
            key_position = torch.arange(end, device=self.device)[None, :]
            mask = key_position <= query_position
            if window >= 0:
                mask &= key_position >= query_position - window
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=1 / math.sqrt(DIM)
            )
            outputs.append(output.transpose(0, 1))
        return torch.cat(outputs)

    def check(self, outputs: list[torch.Tensor], spans: Spans, step: str) -> None:
        for layer, output in enumerate(outputs):
            expected = self.reference(layer, spans)
            actual = output.reshape(-1, HEADS, DIM).float()[: len(expected)]
            error = (actual - expected).norm(dim=-1) / expected.norm(dim=-1)
            assert error.max() < 0.03, f"{step}, layer {layer}: {error.max().item():.4f}"

    def run_eager(self, phase: str, spans: Spans, step: str) -> None:
        batch = self.batch(phase, spans)
        with self.ctx.forward_batch(batch):
            self.backend.prepare_metadata(batch)
            outputs = [
                self.attend(layer, *self.inputs(layer, spans), batch).clone() for layer in range(2)
            ]
        self.check(outputs, spans, step)

    def capture(self, stream: torch.cuda.Stream) -> Callable[[Spans, str], None]:
        """Capture one decode graph over both layers and return its replay function."""
        self.backend.init_capture_graph(max_seq_len=self.max_len, bs_list=[GRAPH_BS])
        buffers = [self.inputs(layer, [(0, 0, 1)], GRAPH_BS - 1) for layer in range(2)]
        results = [torch.zeros_like(buffers[layer][0]) for layer in range(2)]
        out_loc = torch.zeros(GRAPH_BS, dtype=torch.int32, device=self.device)
        batch = self.batch("decode", [], padded_size=GRAPH_BS)
        batch.size, batch.out_loc = GRAPH_BS, out_loc
        self.backend.prepare_for_capture(batch)

        def body() -> None:
            for layer in range(2):
                output = self.attend(layer, *buffers[layer], batch)
                results[layer].copy_(output.view_as(results[layer]))

        graph = torch.cuda.CUDAGraph()
        with self.ctx.forward_batch(batch):
            body()
            stream.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                body()

        def replay(spans: Spans, step: str) -> None:
            padding = GRAPH_BS - len(spans)
            live = self.batch("decode", spans, padded_size=GRAPH_BS)
            out_loc.copy_(live.out_loc)
            live.out_loc = out_loc
            for layer in range(2):
                for buffer, value in zip(buffers[layer], self.inputs(layer, spans, padding)):
                    buffer.copy_(value)
            self.backend.prepare_for_replay(live)
            graph.replay()
            self.check(results, spans, step)

        return replay


@pytest.mark.cuda
@pytest.mark.parametrize("backend", ["fa", "fi"])
@pytest.mark.parametrize("window", [7, 1023])
def test_sliding_window_attention(
    backend: str, window: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windowed and full layers match a band-masked reference in prefill, decode, and replay."""
    model_config = SimpleNamespace(
        head_dim=DIM, sliding_window_size=window, has_relative_attention=False
    )
    reason = selector._unsupported_reason(
        backend,
        SimpleNamespace(model_config=model_config),
        torch.cuda.get_device_capability(),
        page_size=1,
    )
    if reason is not None:
        pytest.skip(reason)
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        requests = _Requests(backend, window, monkeypatch)
        lengths = requests.lengths
        first = [max(1, (length - DECODE_STEPS) // 2) for length in lengths]
        second = [max(start, length - DECODE_STEPS) for start, length in zip(first, lengths)]
        requests.run_eager("prefill", [(i, 0, end) for i, end in enumerate(first)], "prefill")
        extend = [(i, first[i], second[i]) for i in range(len(lengths)) if second[i] > first[i]]
        requests.run_eager("prefill", extend, "prefill on a cached prefix")

        def decode_spans(step: int) -> Spans:
            positions = [start + step for start in second]
            return [(i, p, p + 1) for i, p in enumerate(positions) if p < lengths[i]]

        for step in range(DECODE_STEPS // 2):
            requests.run_eager("decode", decode_spans(step), f"eager decode {step}")
        replay = requests.capture(stream)
        for step in range(DECODE_STEPS // 2, DECODE_STEPS):
            replay(decode_spans(step), f"graph decode {step}")
        # The cached prefix exceeds the window, so this prefill reads a trimmed prefix.
        requests.run_eager("prefill", [(0, window + 20, lengths[0])], "prefill after graph replay")
        stream.synchronize()
