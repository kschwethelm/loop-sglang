# Divergences from SGLang

Layers, parameter creation, weight loaders, the model loader and each model's `load_weights` are trimmed copies of SGLang v0.5.20 (commit `94602c9`).
A trimmed copy starts from SGLang's file, deletes the branches for unsupported features, and keeps every surviving line in SGLang's order and wording.
Forward bodies keep Loop-SGLang's code and kernels.

Each ported file opens with a header that names its SGLang source and lists its divergences by category.
Each divergence inside a file carries a one-line comment naming its category.
This page holds only what spans files.

## Categories

* **Global context:** forwards read the batch, positions, attention metadata and the MoE backend from `get_global_ctx()`, where SGLang passes `forward_batch` and a `TopK` output.
* **Loops:** looping, continuous depth-wise batching, exit gates and the prelude, core and coda stages.
* **Kernels:** forward bodies keep Loop-SGLang's kernels, `AttentionLayer` replaces `RadixAttention`, and the fused residual `RMSNormFused` replaces `LayerCommunicator`.
* **Removed features:** deleted branches and arguments.
* **Config:** models take Loop-SGLang's `ModelConfig`, where SGLang passes the Hugging Face config.

## Removed constructor arguments

Constructor arguments survive only when a surviving line reads them.
Passing a removed argument from a copied SGLang call site raises `TypeError` at construction.

| Argument | Layers | Reason |
| --- | --- | --- |
| `reduce_results` | `RowParallelLinear`, `FusedMoE` | The layers always all-reduce at TP>1. |
| `tp_rank`, `tp_size` | linear layers | Layers read the ranks through `get_parallel()`. |
| `use_presharded_weights` | linear and embedding layers, `FusedMoE` | Presharded checkpoints are not supported. |
| `use_dp_attention_reduce`, `use_attn_tp_group`, `enable_tp` | linear and embedding layers | Data-parallel attention and replicated embeddings are not supported. |
| `org_num_embeddings` | embedding layers | LoRA-added vocabulary is not supported. |
| `routing_method_type` and the other `FusedMoE` backend arguments | `FusedMoE` | Loop-SGLang's MoE backend selects the kernel. |
| `start_layer`, `alt_stream` | Qwen decoder layers and attention | Pipeline parallelism and the alternate stream are not supported. |

`FusedMoE` adds `renormalize`, which SGLang keeps in `TopK`.

## Signatures that differ

| Function | SGLang | Loop-SGLang |
| --- | --- | --- |
| `model_loader.get_model` | `get_model(*, model_config, load_config, device_config)` | `get_model(*, engine_config)` |
| `FusedMoE.forward` | `forward(hidden_states, topk_output)` | `forward(hidden_states, router_logits) -> Tensor`, all-reduced at TP>1 |
| `UnquantizedFusedMoEMethod.apply` | `apply(layer, dispatch_output)` | `apply(layer, x, router_logits) -> Tensor`, which calls the MoE backend |
| `ParallelLMHead.forward` | raises; `LogitsProcessor` projects | selects the last row of each prefill request and returns logits through `project` |
| Model constructors | `(config, quant_config, prefix)` with the Hugging Face config | `(config, quant_config, prefix)` with `ModelConfig` |
| `AttentionLayer` | `RadixAttention(num_heads, head_dim, scaling, num_kv_heads, layer_id)` with per-rank head counts | `AttentionLayer(layer_id, num_qo_heads, num_kv_heads, head_dim)` with global head counts |

## Other differences

* `get_parallel()` returns a view with only the tensor-parallel fields that surviving lines read; attention and MoE use the tensor-parallel group, and `moe_ep_size` is 1.
* Parameters are created with `requires_grad=False`, biases included.
* A tied LM head is built on the meta device and then shares the embedding's parameter through `ParallelLMHead.tie_weights`, where SGLang uses the embedding module as the head.
* `ParallelLMHead.project` slices logits to the unpadded vocabulary at every tensor-parallel size.
* Checkpoints with a `quantization_config` are rejected at startup.
