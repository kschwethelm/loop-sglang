# Loop-SGLang (ICLR 2027)

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=pluY5EzoJH)
[![arXiv](https://img.shields.io/badge/arXiv-2608.09444-b31b1b.svg)](https://arxiv.org/abs/2608.09444)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://kschwethelm.github.io/continuous-depth-batching/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Official implementation of the paper "Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching".**

Loop-SGLang is a research inference framework for studying efficient serving of looped language models.
It started as a fork of [Mini-SGLang](https://github.com/sgl-project/mini-sglang) and has progressively adopted [SGLang](https://github.com/sgl-project/sglang)’s runtime architecture to support evaluation under realistic serving conditions.
Its primary focus is recurrent computation, adaptive depth, scheduling and KV cache management.
The framework is under active development and is intended for research and experimentation.

Loop-SGLang introduces the first efficient method for serving depth-adaptive looped language models via Continuous Depth Batching (CDB).
CDB forms new batches between loop steps, allowing individual tokens to exit at different depths.

## Features for Looped Models

- **Efficient scheduling**: Full-depth CB and depth-adaptive CDB schedulers, including an optional C++ scheduler for CDB inspired by [LoopServe](https://arxiv.org/abs/2612.20507).
- **Separate prefill and decode depths**: Configure different numbers of loop steps for prompt processing and token generation.
- **Supported looped models**: All four [Ouro](https://huggingface.co/collections/KristianS7/looped-lm-serving-inference) versions, [Huginn](https://huggingface.co/KristianS7/huginn-0125), [Dory 1.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16), [Dory 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), and [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) ([Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base), [varloop](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)).
  For Ouro and Huginn, use our model forks: [forks on HF](https://huggingface.co/collections/KristianS7/looped-lm-serving-inference).
- **Looped KV caches**: Depth-indexed, last-exited, and fully shared looped KV policies.
- **Downstream task evaluation**: [lm-eval](https://github.com/eleutherai/lm-evaluation-harness) integration, including continuation likelihood with forced decoding needed for evaluating early exits and shared KV caches.
- **Runtime benchmarking**:  via `loopsgl.benchmark`.

## Reproducing the CDB Paper

The [experiment guide](experiments/cdb-paper/README.md) maps the scripts to the figures and tables in the [CDB paper](https://arxiv.org/abs/2608.09444).
The default cache sizes target a single 80 GB H100.

## General Inference Features

- **Closeness to SGLang**: We keep implementations and parameter names as close as possible to SGLang for easy code entry.
- **Advanced Optimizations**:
  - **Radix Cache**: Reuses KV cache for shared prefixes across requests.
  - **Chunked Prefill**: Reduces peak memory usage for long-context serving.
  - **Overlap Scheduling**: Hides CPU scheduling overhead with GPU computation.
  - **Tensor Parallelism**: Scales inference across multiple GPUs.
  - **Optimized Kernels**: Integrates **FlashAttention** and **FlashInfer** for maximum efficiency.
  - **Retraction**: When KV cache is full, retract running sequences via CPU offloading or recomputation.
  - **CUDA Graphs**: Reduces kernel launch overhead during prefill and decode.
  - ...

## Quick Start

> **⚠️ Platform Support**: Loop-SGLang currently supports **Linux only** (x86_64 and aarch64). FlashAttention 3 (`sgl-fa3`) has only x86_64 wheels, so aarch64 uses the FlashInfer attention backend. Windows and macOS are not supported due to dependencies on Linux-specific CUDA kernels (`sglang-kernel`, `flashinfer`). We recommend using [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) on Windows or Docker for cross-platform compatibility.

### 1. Environment Setup

We recommend using `uv` for a fast and reliable installation (note that `uv` does not conflict with `conda`).

```bash
# Create a virtual environment (Python 3.11+ required)
uv venv --python=3.12
source .venv/bin/activate
```

**Prerequisites**: Loop-SGLang relies on CUDA kernels that are JIT-compiled. Ensure you have the **NVIDIA CUDA Toolkit 13** installed, since the PyTorch wheels are built for CUDA 13.4, and that your driver supports CUDA 13. You can check your driver's CUDA capability with `nvidia-smi`.

### 2. Installation

Install Loop-SGLang directly from source.
The Python package is `loopsgl`, and the CLI runs with `loopsgl serve`.

```bash
git clone https://github.com/kschwethelm/loop-sglang.git
cd loop-sglang && uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e .
```

Inkling 2 (Hopper / SM90 GPUs only) and FlashAttention 4 on Blackwell GPUs use the kernels of the `sglang` package, which is an optional extra.
Install it with `uv` from the repository root, since `pyproject.toml` replaces SGLang's own dependency pins there.

```bash
uv pip install -e ".[sglang]"
```

<details>
<summary><b>💡 Installing on Windows (WSL2)</b></summary>

Since Loop-SGLang requires Linux-specific dependencies, Windows users should use WSL2:

1. **Install WSL2** (if not already installed):
   ```powershell
   # In PowerShell (as Administrator)
   wsl --install
   ```

2. **Install CUDA on WSL2**:
   - Follow [NVIDIA's WSL2 CUDA guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
   - Ensure your Windows GPU drivers support WSL2

3. **Install Loop-SGLang in WSL2**:
   ```bash
   # Inside WSL2 terminal
   git clone https://github.com/kschwethelm/loop-sglang.git
   cd loop-sglang && uv venv --python=3.12 && source .venv/bin/activate
   uv pip install -e .
   ```

4. **Access from Windows**: The server will be accessible at `http://localhost:1919` from Windows browsers and applications.

</details>

<details>
<summary><b>🐳 Running with Docker</b></summary>

**Prerequisites**:
- [Docker](https://docs.docker.com/get-docker/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

1. **Build the Docker image**:
   ```bash
   docker build -t loopsgl .
   ```

2. **Run the server**:
   ```bash
   docker run --gpus all -p 1919:1919 \
       loopsgl --model KristianS7/Ouro-1.4B --exit-threshold 0.2 --host 0.0.0.0
   ```

3. **Run in interactive shell mode**:
   ```bash
   docker run -it --gpus all \
       loopsgl --model KristianS7/Ouro-1.4B-Thinking --exit-threshold 0.2 --shell
   ```

4. **Using Docker Volumes for persistent caches** (recommended for faster subsequent startups):
   ```bash
   docker run --gpus all -p 1919:1919 \
       -v huggingface_cache:/app/.cache/huggingface \
       -v tvm_cache:/app/.cache/tvm-ffi \
       -v flashinfer_cache:/app/.cache/flashinfer \
       loopsgl --model KristianS7/Ouro-1.4B --host 0.0.0.0
   ```

</details>

### 3. Online Serving

Launch an OpenAI-compatible API server with a single command.

```bash
# Deploy Ouro or Huginn with the default depth-indexed loop cache
loopsgl serve --model "KristianS7/Ouro-1.4B"
loopsgl serve --model "KristianS7/huginn-0125"
# Deploy Ouro with early-exit and CDB
loopsgl serve --model "KristianS7/Ouro-1.4B-Thinking" --exit-threshold 0.2

# Deploy Ouro 2.6B on 2 GPUs with Tensor Parallelism, on port 30000
loopsgl serve --model "KristianS7/Ouro-2.6B-Thinking" --exit-threshold 0.2 --tp 2 --port 30000
```

Once the server is running, you can send requests using standard tools like `curl` or any OpenAI-compatible client.

### 4. Interactive Shell

Chat with your model directly in the terminal by adding the `--shell` flag.

```bash
loopsgl serve --model "KristianS7/Ouro-1.4B-Thinking" --exit-threshold 0.2 --shell
```

![shell-example](assets/shell.png)

Use `/clear` to clear the chat history.
Reasoning traces are displayed in italic text and loop steps are colored.
Use `/colors` to toggle shell styling.

### 5. Accuracy Evaluation

Install the optional `eval` dependencies to run generation and continuation likelihood benchmarks.
For example, run GSM8K generation on Ouro with early exits:

```bash
uv run --extra eval python -m loopsgl.evaluation run --model loopsgl \
    --model_args pretrained=KristianS7/Ouro-1.4B,loop_cache_policy=last_exited,exit_threshold=0.2,max_gen_toks=256 \
    --tasks gsm8k_cot --num_fewshot 3 --batch_size auto
```

Likelihood scoring uses prefill for non-looped models and full-depth CB with depth-indexed KV.
Early exits and shared KV require forced decoding as otherwise the tokens attend to the wrong KV states.
The model decodes the continuation token by token using KV cache, as in normal generation, but receives the continuation token as the next input instead of its own prediction.
We collect the log probabilities of the continuation tokens.
Set `score_first_token_in_decode=True` to score the first continuation token through decode as well.
For example, run HellaSwag with early exits:

```bash
uv run --extra eval python -m loopsgl.evaluation run --model loopsgl \
    --model_args pretrained=KristianS7/Ouro-1.4B,loop_cache_policy=last_exited,exit_threshold=0.2,score_first_token_in_decode=True \
    --tasks hellaswag --num_fewshot 10 --batch_size auto
```

## 📚 Learn More

- **[System Architecture](./docs/structures.md)**: Dive deep into the design and data flow of Mini-SGLang.

## Citation

If you find our code helpful, please cite our paper:

```bibtex
@inproceedings{schwethelm2027cdb,
  title={Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching},
  author={Kristian Schwethelm and Daniel Rueckert and Georgios Kaissis},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=pluY5EzoJH}
}
```
