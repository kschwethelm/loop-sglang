#!/usr/bin/env bash
# Shared model settings and same-pass accuracy, throughput, and depth evaluation.

set -euo pipefail

MODEL="${MODEL:-ouro}"
case "$MODEL" in
    ouro)
        default_width=64; default_length=4096; default_page=1; default_watermark=0.0
        default_fewshot=3; default_generation=256; default_coda=1
        ;;
    ouro-thinking)
        default_width=32; default_length=8192; default_page=1; default_watermark=0.3
        default_fewshot=3; default_generation=4096; default_coda=1
        ;;
    huginn)
        default_width=64; default_length=4096; default_page=16; default_watermark=0.0
        default_fewshot=8; default_generation=256; default_coda=16
        ;;
    *) echo "unknown MODEL '$MODEL' (expected: ouro, ouro-thinking, huginn)" >&2; exit 1 ;;
esac
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$default_length}"
PAGE_SIZE="${PAGE_SIZE:-$default_page}"
WATERMARK="${WATERMARK:-$default_watermark}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:--1}"
source "$(dirname -- "${BASH_SOURCE[0]}")/../_common.sh"
case "$MODEL" in
    ouro) MODEL_ID="$OURO_1_4B_MODEL_ID" ;;
    ouro-thinking) MODEL_ID="$OURO_1_4B_THINKING_MODEL_ID" ;;
    huginn) MODEL_ID="$HUGINN_MODEL_ID" ;;
esac
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-$default_width}"
MIN_FREE_SLOTS_DELAY="${MIN_FREE_SLOTS_DELAY:-8}"
MIN_CODA_BATCH_SIZE="${MIN_CODA_BATCH_SIZE:-$default_coda}"
NUM_FEWSHOT="${NUM_FEWSHOT:-$default_fewshot}"
MAX_GEN_TOKS="${MAX_GEN_TOKS:-$default_generation}"
TASK="${TASK:-gsm8k_cot}"
SEED="${SEED:-0}"
REPEATS="${REPEATS:-1}"
MIN_EXIT_DEPTH="${MIN_EXIT_DEPTH:-2}"
# Greedy decoding by default. Sampled runs set, for example, "do_sample=True,temperature=1.0",
# with SEED seeding the sampler.
GEN_KWARGS="${GEN_KWARGS:-do_sample=False}"

eval_args=(
    --tasks "$TASK" --num_fewshot "$NUM_FEWSHOT" --batch_size auto
    --gen_kwargs "$GEN_KWARGS,max_gen_toks=$MAX_GEN_TOKS" --seed "$SEED" --log_samples
)
if [[ -n "${LIMIT:-}" ]]; then
    eval_args+=(--limit "$LIMIT")
fi
if [[ "$MODEL" == ouro-thinking ]]; then
    eval_args+=(--apply_chat_template --fewshot_as_multiturn false)
fi

run_accuracy_eval() {
    local scheduler="$1" policy="$2" steps="$3" gate="${4:-}" threshold="${5:-}"
    local prefill_steps="${6:-}"
    if [[ "$prefill_steps" == "$steps" ]]; then
        prefill_steps=""
    fi
    local page_size="$PAGE_SIZE" model_args result_path override_json="{}"
    local disable_lookahead=False gate_type=early_exit minimum="$MIN_EXIT_DEPTH"
    if [[ "$policy" == last_exited ]]; then
        page_size=1
    fi
    if [[ "$MODEL" == huginn ]]; then
        override_json="$HUGINN_MODEL_OVERRIDE_ARGS"
    fi
    result_path="$OUTPUT_PATH/${scheduler}_${policy}_steps_${steps}"
    if [[ -n "$prefill_steps" ]]; then
        result_path+="_prefill_${prefill_steps}"
    fi
    if [[ "$scheduler" == cdb ]]; then
        case "$gate" in
            full_depth) ;;
            early_exit_immediate | early_exit_cpp) disable_lookahead=True ;;
            early_exit_delayed) minimum=$((MIN_EXIT_DEPTH - 1)) ;;
            lookahead | preloop) gate_type="$gate" ;;
            *) echo "unknown gate '$gate'" >&2; return 1 ;;
        esac
        if [[ "$MODEL" != huginn ]]; then
            override_json="{\"exit_gate_type\":\"$gate_type\",\"min_loop_steps\":$minimum}"
        fi
        result_path+="_${gate}"
        if [[ "$gate" != full_depth ]]; then
            result_path+="_threshold_${threshold}"
        fi
    fi
    mkdir -p -- "$result_path"
    result_path="$(realpath -- "$result_path")"
    model_args="pretrained=$MODEL_ID,scheduler=$scheduler,loop_cache_policy=$policy,loop_steps=$steps"
    if [[ -n "$prefill_steps" ]]; then
        model_args+=",prefill_loop_steps=$prefill_steps"
    fi
    model_args+=",dtype=$DTYPE,attention_backend=$ATTENTION_BACKEND,page_size=$page_size,max_model_len=$MAX_MODEL_LEN"
    model_args+=",max_running_req=$MAX_RUNNING_REQUESTS,min_free_slots_delay=$MIN_FREE_SLOTS_DELAY"
    model_args+=",max_prefill_tokens=$MAX_PREFILL_TOKENS,chunked_prefill_size=$CHUNKED_PREFILL_SIZE"
    model_args+=",admission_policy=greedy"
    model_args+=",memory_ratio=$MEMORY_RATIO,watermark=$WATERMARK,retraction_mode=$RETRACTION_MODE"
    model_args+=",disable_radix_cache=$DISABLE_RADIX_CACHE,max_gen_toks=$MAX_GEN_TOKS"
    if [[ "$MODEL" == ouro-thinking ]]; then
        model_args+=",think_end_token=</think>"
    fi
    if [[ "$scheduler" == cdb ]]; then
        if [[ "$gate" != full_depth ]]; then
            model_args+=",exit_threshold=$threshold"
        fi
        model_args+=",min_coda_batch_size=$MIN_CODA_BATCH_SIZE"
        model_args+=",disable_lookahead_exit=$disable_lookahead"
        if [[ "$gate" == early_exit_cpp ]]; then
            model_args+=",cpp_scheduler=immediate"
        fi
    fi
    local repeat timestamp
    for ((repeat=0; repeat<REPEATS; repeat++)); do
        timestamp="$(date -u +%Y%m%dT%H%M%S%N)"
        echo "=== $MODEL_ID: $TASK, $scheduler, depth $steps${prefill_steps:+, prefill $prefill_steps}, KV $policy${gate:+, $gate}${threshold:+, threshold $threshold}, $timestamp ==="
        log_experiment "$result_path" "$timestamp" \
            uv run --frozen --extra eval --project "$REPO_ROOT" \
            python -u -m loopsgl.evaluation run --model loopsgl \
            --model_args "$model_args,timing_output=$result_path/timing_$timestamp.json,exit_depth_output=$result_path/depths_$timestamp.json" \
            "json_model_override_args='$override_json'" \
            "${eval_args[@]}" --output_path "$result_path"
    done
}
