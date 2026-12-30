#!/usr/bin/env bash
# GSM8K accuracy and exit depth of each early-exit gate across exit thresholds.
# The fixed-depth CB baselines come from accuracy_throughput.sh, which uses the same engine settings.
#
# Run with:
# - MODEL=ouro bash experiments/cdb-paper/ablations/accuracy_gates.sh
# - MODEL=huginn bash experiments/cdb-paper/ablations/accuracy_gates.sh

set -euo pipefail
MODEL="${MODEL:-ouro}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/ablations/accuracy-gates/$MODEL}"
source "$(dirname -- "${BASH_SOURCE[0]}")/_accuracy_common.sh"

case "$MODEL" in
    ouro)
        LOOP_STEPS="${LOOP_STEPS:-4}"
        CACHE_POLICY=last_exited
        GATES="${GATES-early_exit_immediate early_exit_delayed lookahead preloop}"
        THRESHOLDS="${THRESHOLDS-0.0001 0.06 0.1 0.2 0.3 0.4 0.45 0.5 0.7 1.0}"
        ;;
    huginn)
        # Below the checkpoint's trained 32: accuracy is flat within noise above 16.
        LOOP_STEPS="${LOOP_STEPS:-16}"
        CACHE_POLICY=shared
        GATES="${GATES-early_exit_immediate early_exit_delayed}"
        THRESHOLDS="${THRESHOLDS-0.02 0.023 0.03 0.044 0.06 0.08 0.1 0.14 0.16 0.2}"
        ;;
    *) echo "unknown MODEL '$MODEL' (expected: ouro, huginn)" >&2; exit 1 ;;
esac

for gate in $GATES; do
    for threshold in $THRESHOLDS; do
        run_accuracy_eval cdb "$CACHE_POLICY" "$LOOP_STEPS" "$gate" "$threshold"
    done
done
