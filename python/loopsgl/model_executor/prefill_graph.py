# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Token-bucket prefill graphs with eager attention and logits processing.

The capture layout follows SGLang's breakable prefill runner.
Graphs are prepared with attention stubs before KV allocation, so their memory is
included in the model runner's KV budget and no capture writes reach request KV.
"""

from __future__ import annotations

import copy
import gc
from bisect import bisect_left
from functools import partial
from typing import TYPE_CHECKING, Callable

import torch
from tqdm import tqdm

from loopsgl.core import ForwardBatch, get_global_ctx
from loopsgl.distributed import get_tp_info
from loopsgl.layers.logits_processor import LogitsMetadata, LogitsProcessor, LogitsProcessorOutput
from loopsgl.utils import init_logger
from loopsgl.utils.breakable_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    prefill_graph_warmup,
)

if TYPE_CHECKING:
    from loopsgl.attention import BaseAttnBackend
    from loopsgl.attention.inkling_sconv_backend import PrefillGraphSconvMetadata
    from loopsgl.models import BaseLLMModel

    from .config import EngineConfig

logger = init_logger(__name__)

# The default buckets of models with short convolutions, whose many layer visits make each graph
# expensive to capture. The sizes include 64, 80, 256, 512 and 1024, where kernels of Inkling 2
# switch, so that padding rarely selects another one. Above 1,024 tokens, SGLang's sizes and the
# token limit follow.
SCONV_PREFILL_GRAPH_BUCKETS = (
    *(4, 8, 16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256),
    *(320, 384, 448, 512, 640, 768, 896, 1024),
)
# The request rows of the captured convolution kernels, as SGLang derives them for its default
# chunked prefill size.
SCONV_PREFILL_GRAPH_MAX_REQ = 16
# The largest share of padding in buckets above 1,024 tokens. More padding costs a prefill more than
# the graph saves. Under load, the short launch lets the scheduler process the previous batch sooner.
SCONV_PREFILL_GRAPH_LONG_PADDING = 1 / 16


def prefill_graph_buckets(max_num_tokens: int) -> list[int]:
    """Return SGLang's dense token schedule capped at the prefill limit."""
    if max_num_tokens < 1:
        raise ValueError("The prefill graph token limit must be positive")
    sizes = (
        list(range(4, 33, 4))
        + list(range(48, 257, 16))
        + list(range(288, 513, 32))
        + list(range(576, 1025, 64))
        + list(range(1280, 4097, 256))
        + list(range(4608, max_num_tokens + 1, 512))
    )
    return [size for size in sizes if size <= max_num_tokens]


class PrefillGraphRunner:
    """Replay the transformer body while using live request metadata in breaks."""

    def __init__(
        self,
        *,
        model: BaseLLMModel,
        config: EngineConfig,
        device: torch.device,
        stream: torch.cuda.Stream,
        tp_cpu_group: torch.distributed.ProcessGroup,
    ) -> None:
        self.model = model
        self.device = device
        self.stream = stream
        self.graphs: dict[int, BreakableCUDAGraph] = {}
        self.capture_batches: dict[int, ForwardBatch] = {}
        self.num_replays = 0
        self.buckets: list[int] = []
        self.max_req: int | None = None
        self.limit_long_padding = False
        self.sconv_metadata: PrefillGraphSconvMetadata | None = None
        if config.cuda_graph_backend_prefill == "disabled":
            return
        # Every registered model exposes the same hidden-state/logits split.
        limit = min(
            config.cuda_graph_max_bs_prefill or config.max_forward_len,
            config.max_forward_len,
        )
        has_sconv_state = config.model_config.has_sconv_state
        if config.cuda_graph_bs_prefill is not None:
            self.buckets = sorted(config.cuda_graph_bs_prefill)
        elif has_sconv_state:
            self.buckets = [size for size in SCONV_PREFILL_GRAPH_BUCKETS if size <= limit]
            longest = SCONV_PREFILL_GRAPH_BUCKETS[-1]
            if limit > longest:
                self.limit_long_padding = True
                sizes = {size for size in prefill_graph_buckets(limit) if size > longest}
                self.buckets += sorted(sizes | {limit})
        else:
            self.buckets = prefill_graph_buckets(limit)
        if not self.buckets:
            return
        if self.buckets[-1] > limit:
            raise ValueError(
                "Prefill graph buckets exceed the configured forward or sequence limit"
            )
        max_tokens = self.buckets[-1]
        self.input_ids = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros_like(self.input_ids)
        self.output = torch.empty(
            (max_tokens, config.model_config.hidden_size), dtype=config.dtype, device=device
        )
        # The index of the padding request.
        self.padding_req_pool_idx = config.max_running_req
        if has_sconv_state:
            from loopsgl.attention.inkling_sconv_backend import PrefillGraphSconvMetadata

            self.max_req = min(SCONV_PREFILL_GRAPH_MAX_REQ, config.max_running_req)
            self.sconv_metadata = PrefillGraphSconvMetadata(
                get_global_ctx().sconv_state_pool, self.max_req, max_tokens
            )
        self.pool = torch.cuda.graph_pool_handle()
        barrier = (
            partial(torch.distributed.barrier, group=tp_cpu_group)
            if get_tp_info().size > 1
            else None
        )
        self._capture(barrier)

    def _capture(self, barrier: Callable[[], None] | None) -> None:
        logger.info_rank0(f"Capturing breakable prefill graphs for token counts: {self.buckets}")
        ctx = get_global_ctx()
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.stream(self.stream), prefill_graph_warmup():
                for count in tqdm(
                    reversed(self.buckets),
                    total=len(self.buckets),
                    desc="Capturing prefill graphs",
                    disable=not get_tp_info().is_primary(),
                ):
                    batch = ForwardBatch(
                        size=1,
                        phase="prefill",
                        req_pool_indices=torch.full(
                            (1,), self.padding_req_pool_idx, dtype=torch.int32, device=self.device
                        ),
                        seq_lens=torch.full((1,), count, dtype=torch.int32, device=self.device),
                        extend_lens=torch.full((1,), count, dtype=torch.int32, device=self.device),
                        seq_lens_cpu=(count,),
                        extend_lens_cpu=(count,),
                    )
                    batch.input_ids = self.input_ids[:count]
                    batch.positions = self.positions[:count]
                    batch.out_loc = torch.zeros(count, dtype=torch.int32, device=self.device)
                    batch.prefill_num_tokens = count
                    if self.sconv_metadata is not None:
                        self.sconv_metadata.refresh(batch, count)
                    graph = BreakableCUDAGraph()
                    with ctx.forward_batch(batch):
                        for _ in range(2):
                            self.output[:count].copy_(self.model.model.forward(batch.input_ids))
                        self.stream.synchronize()
                        if barrier is not None:
                            barrier()
                        with BreakableCUDAGraphCapture(graph, pool=self.pool, barrier_fn=barrier):
                            self.output[:count].copy_(self.model.model.forward(batch.input_ids))
                    self.graphs[count] = graph
                    self.capture_batches[count] = batch
        except BaseException:
            self.destroy()
            raise
        finally:
            if gc_enabled:
                gc.enable()
        self.stream.synchronize()

    def bucket_for(self, batch: ForwardBatch) -> int | None:
        if not batch.is_prefill or not self.buckets:
            return None
        if self.max_req is not None and batch.size > self.max_req:
            return None
        count = sum(batch.extend_lens_cpu)
        if count < 1:
            return None
        index = bisect_left(self.buckets, count)
        if index == len(self.buckets):
            return None
        bucket = self.buckets[index]
        if self.limit_long_padding and bucket > SCONV_PREFILL_GRAPH_BUCKETS[-1]:
            return bucket if bucket - count <= SCONV_PREFILL_GRAPH_LONG_PADDING * bucket else None
        # Upstream rejects replay when padding would more than double the work.
        return bucket if bucket <= 2 * count else None

    def replay(
        self,
        batch: ForwardBatch,
        attn_backend: BaseAttnBackend,
        *,
        timing_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None,
        logits_metadata: LogitsMetadata | None = None,
    ) -> torch.Tensor | LogitsProcessorOutput:
        bucket = self.bucket_for(batch)
        if bucket is None:
            raise ValueError("Prefill batch is not eligible for CUDA graph replay")
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Prefill graphs must replay on the model runner stream")
        count = sum(batch.extend_lens_cpu)
        self.input_ids[:count].copy_(batch.input_ids)
        self.positions[:count].copy_(batch.positions)
        self.input_ids[count:bucket].zero_()
        self.positions[count:bucket].zero_()
        live_batch = copy.copy(batch)
        live_batch.input_ids = self.input_ids[:bucket]
        live_batch.positions = self.positions[:bucket]
        # Request axes and KV write indices retain their real, unpadded lengths.
        live_batch.prefill_num_tokens = count
        with get_global_ctx().forward_batch(live_batch):
            attn_backend.prepare_metadata(live_batch)
            if self.sconv_metadata is not None:
                self.sconv_metadata.refresh(live_batch, bucket)
            live_batch.record_metadata_ready()
            batch.metadata_ready = live_batch.metadata_ready
            batch.attn_metadata = live_batch.attn_metadata
            if timing_events is not None:
                timing_events[0].record(self.stream)
            self.graphs[bucket].replay()
            self.num_replays += 1
            if logits_metadata is not None:
                logits = LogitsProcessor().forward(
                    self.output[:count], self.model.lm_head, live_batch, logits_metadata
                )
            else:
                logits = self.model.lm_head.forward(self.output[:count])
            if timing_events is not None:
                timing_events[1].record(self.stream)
            return logits

    def destroy(self) -> None:
        """Release closures and graph pools before distributed teardown."""
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.capture_batches.clear()
