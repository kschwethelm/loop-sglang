# Adapted from SGLang v0.5.20: python/sglang/test/runners.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: embedding, reward and cross-encoder models, LoRA, images, speculative
# decoding, data parallelism, token_ids_logprob, the long prompt file, CI cache validation, the
# Gemma 2 SDPA patch, GPU-release waiting and the SRTRunner options Loop-SGLang's Engine lacks.
# Loops: the HFRunner input forward runs under no_grad, and HFRunner can generate without the KV
# cache (use_cache), because the Ouro fork's remote code decodes degenerate text from its cache.
# Config: SRTRunner builds Loop-SGLang's Engine, whose logprob path requires the radix cache,
# retraction and chunked prefill to be off; Engine responses carry no prompt_tokens, so the
# prompt length is taken from the input logprobs.

import multiprocessing as mp
import queue as queue_mod
from dataclasses import dataclass
from types import TracebackType
from typing import List, Optional, Self, Tuple, Union

import torch
import torch.nn.functional as F
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from loopsgl.entrypoints.engine import Engine
from loopsgl.test.test_utils import calculate_rouge_l
from loopsgl.utils.hf_transformers.tokenizer import get_tokenizer

DEFAULT_PROMPTS = [
    "Apple is red. Banana is Yellow. " * 800 + "Apple is",
    "The capital of the United Kingdom is",
    "Today is a sunny day and I like",
    "AI is a field of computer science focused on",
    # the output of gemma-2-2b from SRT is unstable on the commented prompt
    # "The capital of France is",
]

NUM_TOP_LOGPROBS = 5


def get_top_logprobs(logits: torch.Tensor, k: int) -> torch.Tensor:
    logprobs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    del logits
    logprobs, top_indices = torch.topk(logprobs, k=k, dim=-1)
    return logprobs


@dataclass
class ModelOutput:
    output_strs: List[str] = None
    output_ids: List[int] = None
    top_input_logprobs: List[torch.Tensor] = None
    top_output_logprobs: List[torch.Tensor] = None
    top_output_logprob_idx: List[List[int]] = None
    input_token_logprobs_lst: List[List[Tuple[float, int, None]]] = None
    output_token_logprobs_lst: List[List[Tuple[float, int, None]]] = None


class HFRunner:
    def __init__(
        self,
        model_path: str,
        torch_dtype: torch.dtype,
        model_type: str = "generation",
        output_str_only: bool = False,
        trust_remote_code: bool = False,
        use_cache: bool = True,
    ) -> None:
        self.model_type = model_type
        self.output_str_only = output_str_only
        self.trust_remote_code = trust_remote_code
        self.use_cache = use_cache

        self.in_queue = mp.Queue()
        self.out_queue = mp.Queue()

        self.model_proc = mp.Process(
            target=self.start_model_process,
            args=(
                self.in_queue,
                self.out_queue,
                model_path,
                torch_dtype,
            ),
        )
        self.model_proc.start()

    def start_model_process(
        self,
        in_queue: mp.Queue,
        out_queue: mp.Queue,
        model_path: str,
        torch_dtype: torch.dtype,
    ) -> None:
        # Load the model and tokenizer
        if self.model_type == "generation":
            config = AutoConfig.from_pretrained(
                model_path, trust_remote_code=self.trust_remote_code
            )
            if self.trust_remote_code:
                model_cls = AutoModelForCausalLM
            else:
                model_arch = getattr(config, "architectures")[0]
                model_cls = getattr(transformers, model_arch)
            self.base_model = model_cls.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                trust_remote_code=self.trust_remote_code,
                low_cpu_mem_usage=True,
            ).to("cuda")
        else:
            raise Exception(f"Unrecognized model type {self.model_type}")
        self.tokenizer = get_tokenizer(model_path)

        # Run forward
        while True:
            prompts, max_new_tokens = in_queue.get()

            if prompts is not None:
                out_queue.put(
                    self.forward_generation_raw(
                        base_model=self.base_model,
                        prompts=prompts,
                        max_new_tokens=max_new_tokens,
                        tokenizer=self.tokenizer,
                        torch_dtype=torch_dtype,
                        output_str_only=self.output_str_only,
                        use_cache=self.use_cache,
                    )
                )

    def forward(
        self,
        prompts: Union[List[str], List[torch.Tensor]] = DEFAULT_PROMPTS,
        max_new_tokens: int = 8,
    ) -> ModelOutput:
        self.in_queue.put((prompts, max_new_tokens))
        while True:
            try:
                return self.out_queue.get(timeout=5)
            except queue_mod.Empty:
                if not self.model_proc.is_alive() and self.out_queue.empty():
                    exitcode = self.model_proc.exitcode
                    raise RuntimeError(
                        f"HFRunner subprocess died with exit code {exitcode} "
                        f"before producing output"
                    )

    def _stop_model_proc(self) -> None:
        self.model_proc.terminate()
        self.model_proc.join(timeout=30)
        if self.model_proc.is_alive():
            self.model_proc.kill()
            self.model_proc.join()
        self.in_queue = self.out_queue = None

    def terminate(self) -> None:
        self._stop_model_proc()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self._stop_model_proc()

    @staticmethod
    def forward_generation_raw(
        base_model: PreTrainedModel,
        prompts: Union[List[str], List[torch.Tensor]],
        max_new_tokens: int,
        tokenizer: PreTrainedTokenizerBase,
        torch_dtype: torch.dtype,
        output_str_only: bool = False,
        use_cache: bool = True,
    ) -> ModelOutput:
        output_strs = []
        top_input_logprobs = []
        top_output_logprobs = []

        for i, p in enumerate(prompts):
            if isinstance(p, str):
                input_ids = tokenizer.encode(p, return_tensors="pt").to("cuda")
            else:
                input_ids = torch.tensor([p], device="cuda")

            model = base_model

            outputs = model.generate(
                input_ids=input_ids,
                generation_config=GenerationConfig(
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    max_new_tokens=max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=(not output_str_only),
                    # make sure to disable compile
                    disable_compile=True,
                    use_cache=use_cache,
                ),
            )

            text = tokenizer.decode(outputs[0][0][len(input_ids[0]) :], skip_special_tokens=True)

            # Check if the text is empty or only whitespace.
            if not text.strip():
                raise ValueError(
                    "Received an empty text response. Please verify your input or model configuration."
                )
            output_strs.append(text)

            if not output_str_only:
                # outputs.scores: (num_token, 1, vocab_size)
                top_output_logprobs.append(
                    [
                        get_top_logprobs(logits[0], NUM_TOP_LOGPROBS).tolist()
                        for logits in outputs.scores
                    ]
                )
                del outputs

                # Loops: without no_grad, looped models keep every loop step's activations
                # for the long prompt and run out of memory.
                with torch.no_grad():
                    input_logits = model.forward(input_ids).logits[0]
                top_input_logprobs.append(get_top_logprobs(input_logits, NUM_TOP_LOGPROBS).tolist())
                del input_logits

        return ModelOutput(
            output_strs=output_strs,
            top_input_logprobs=top_input_logprobs,
            top_output_logprobs=top_output_logprobs,
        )


class SRTRunner:
    def __init__(
        self,
        model_path: str,
        torch_dtype: torch.dtype,
        model_type: str,
        tp_size: int = 1,
        attention_backend: Optional[str] = None,
        disable_radix_cache: bool = True,
        chunked_prefill_size: Optional[int] = -1,
        cuda_graph_max_bs_decode: int = 4,
    ) -> None:
        self.model_type = model_type
        self.is_generation = model_type == "generation"
        assert self.is_generation, f"Unrecognized model type {model_type}"

        kwargs = {}
        if attention_backend is not None:
            kwargs["attention_backend"] = attention_backend
        self.engine = Engine(
            model_path=model_path,
            dtype=torch_dtype,
            tp_size=tp_size,
            # Match SGLang's SRTRunner mem_fraction_static=0.65 so large-vocab prompt logprobs fit.
            memory_ratio=0.65,
            disable_radix_cache=disable_radix_cache,
            chunked_prefill_size=chunked_prefill_size,
            cuda_graph_max_bs=cuda_graph_max_bs_decode,
            # Config: Loop-SGLang's logprob path requires retraction to be off.
            retraction_mode="none",
            silent_output=True,
            **kwargs,
        )

        self.tokenizer = get_tokenizer(model_path)

    def forward(
        self,
        prompts: Union[List[str], List[torch.Tensor]] = DEFAULT_PROMPTS,
        max_new_tokens: int = 8,
        logprob_start_len: int = 0,
    ) -> ModelOutput:
        return self.forward_generation_raw(
            engine=self.engine,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            logprob_start_len=logprob_start_len,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self.engine.shutdown()
        del self.engine

    @staticmethod
    def forward_generation_raw(
        engine: Engine,
        prompts: Union[List[str], List[torch.Tensor]],
        max_new_tokens: int = 8,
        logprob_start_len: int = 0,
    ) -> ModelOutput:
        # the return value contains logprobs from prefill
        output_strs = []
        output_ids = []
        # Input logprobs. Note that the last item in input logprob is equivalent to
        # the first item in the output logprob.
        top_input_logprobs = []
        input_token_logprobs_lst = []
        top_output_logprobs = []
        output_token_logprobs_lst = []
        top_output_logprob_idx = []

        sampling_params = {"max_new_tokens": max_new_tokens, "temperature": 0}

        for i, prompt in enumerate(prompts):
            response = engine.generate(
                prompt,
                sampling_params=sampling_params,
                return_logprob=True,
                logprob_start_len=logprob_start_len,
                top_logprobs_num=NUM_TOP_LOGPROBS,
            )
            text = response["text"]

            # Check if the text is empty or only whitespace.
            if not text.strip():
                raise ValueError(
                    "Received an empty text response. Please verify your input or model configuration."
                )
            output_strs.append(text)

            input_token_logprobs = response["meta_info"]["input_token_logprobs"]
            output_token_logprobs = response["meta_info"]["output_token_logprobs"]
            logprobs = response["meta_info"]["input_top_logprobs"]

            # Config: the response has no prompt_tokens; the input logprobs cover the prompt.
            assert len(logprobs) == len(input_token_logprobs)

            # The first token logprob has no meaning in sglang.
            input_token_logprobs = input_token_logprobs[1:]
            logprobs = logprobs[1:]
            assert len(input_token_logprobs) == len(logprobs)

            input_token_logprobs_lst.append(input_token_logprobs + [output_token_logprobs[0]])
            output_token_logprobs_lst.append(output_token_logprobs)

            top_input_logprobs.append(
                [[tup[0] for tup in x[:NUM_TOP_LOGPROBS]] for x in logprobs]
                + [
                    [
                        tup[0]
                        for tup in response["meta_info"]["output_top_logprobs"][0][
                            :NUM_TOP_LOGPROBS
                        ]
                    ]
                ]
            )
            top_output_logprobs.append(
                [
                    [tup[0] for tup in x[:NUM_TOP_LOGPROBS]]
                    for x in response["meta_info"]["output_top_logprobs"]
                ]
            )
            top_output_logprob_idx.append(
                [
                    [tup[1] for tup in x[:NUM_TOP_LOGPROBS]]
                    for x in response["meta_info"]["output_top_logprobs"]
                ]
            )

        return ModelOutput(
            output_strs=output_strs,
            output_ids=output_ids,
            top_input_logprobs=top_input_logprobs,
            top_output_logprobs=top_output_logprobs,
            input_token_logprobs_lst=input_token_logprobs_lst,
            output_token_logprobs_lst=output_token_logprobs_lst,
            top_output_logprob_idx=top_output_logprob_idx,
        )


def check_close_model_outputs(
    hf_outputs: ModelOutput,
    srt_outputs: ModelOutput,
    prefill_tolerance: float,
    decode_tolerance: float,
    rouge_l_tolerance: float,
    debug_text: str = "",
    check_logprobs: bool = True,
) -> None:
    # Compare output strings
    print(f"{hf_outputs.output_strs=}")
    print(f"{srt_outputs.output_strs=}")
    rouge_l_scores = calculate_rouge_l(hf_outputs.output_strs, srt_outputs.output_strs)
    print(f"{rouge_l_scores=}")
    assert all(score >= rouge_l_tolerance for score in rouge_l_scores), (
        f"Not all ROUGE-L scores are greater than rouge_l_tolerance={rouge_l_tolerance}"
    )

    if check_logprobs:
        for i in range(len(hf_outputs.output_strs)):
            # Compare input logprobs
            hf_logprobs = torch.Tensor(hf_outputs.top_input_logprobs[i])
            srt_logprobs = torch.Tensor(srt_outputs.top_input_logprobs[i])
            input_len = hf_logprobs.shape[0]
            print("prefill logprobs max_diff", torch.max(abs(hf_logprobs - srt_logprobs)))
            if input_len <= 100:
                assert torch.all(abs(hf_logprobs - srt_logprobs) < prefill_tolerance), (
                    f"prefill logprobs are not all close with {debug_text} "
                    f"prefill_tolerance={prefill_tolerance}."
                    f"{hf_logprobs=}, {srt_logprobs=}"
                )

            # Compare output logprobs
            hf_logprobs = torch.Tensor(hf_outputs.top_output_logprobs[i])
            srt_logprobs = torch.Tensor(srt_outputs.top_output_logprobs[i])

            print("decode logprobs max_diff", torch.max(abs(hf_logprobs - srt_logprobs)))
            if input_len <= 100:
                assert torch.all(abs(hf_logprobs - srt_logprobs) < decode_tolerance), (
                    f"decode logprobs are not all close with {debug_text} "
                    f"decode_tolerance={decode_tolerance}."
                    f"{hf_logprobs=}, {srt_logprobs=}"
                )
