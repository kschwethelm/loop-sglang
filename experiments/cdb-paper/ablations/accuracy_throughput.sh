#!/usr/bin/env bash
# GSM8K accuracy and throughput of CB and CDB configurations.
# The defaults include the paper's accuracy-throughput configurations and immediate exits.
# They were selected from broader sweeps over depths, gates, prompt depths, and thresholds
# to cover each model's speedup range along its accuracy-throughput frontier.
#
# Each configuration list holds one entry per line or per semicolon:
# - CB_CONFIGS: "prefill_depth decode_depth [kv_policy]", with kv_policy defaulting to CB_POLICY
# - CDB_CONFIGS: "gate prefill_depth decode_depth threshold", with gate full_depth taking no threshold
#   The gate early_exit_cpp runs early_exit_immediate on the C++ scheduler.
# CB with a prompt depth below the decode depth needs last_exited or shared KV.
#
# Run the default sweep with:
# - MODEL=ouro bash experiments/cdb-paper/ablations/accuracy_throughput.sh
# - MODEL=ouro-thinking bash experiments/cdb-paper/ablations/accuracy_throughput.sh
# - MODEL=huginn bash experiments/cdb-paper/ablations/accuracy_throughput.sh
#
# Run other configurations by overriding the lists, for example:
# MODEL=ouro CB_POLICY=last_exited CB_CONFIGS="2 4; 3 4" CDB_CONFIGS="full_depth 2 4" \
#     OUTPUT_PATH=outputs/ablations/accuracy-throughput-explore/ouro \
#     bash experiments/cdb-paper/ablations/accuracy_throughput.sh

set -euo pipefail
MODEL="${MODEL:-ouro}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/ablations/accuracy-throughput/$MODEL}"
source "$(dirname -- "${BASH_SOURCE[0]}")/_accuracy_common.sh"

case "$MODEL" in
    ouro)
        CB_POLICY="${CB_POLICY:-depth_indexed}"
        CDB_POLICY="${CDB_POLICY:-last_exited}"
        CB_CONFIGS="${CB_CONFIGS-
            4 4
            3 4 last_exited
            2 4 last_exited
            3 3
            2 2
        }"
        CDB_CONFIGS="${CDB_CONFIGS-
            early_exit_delayed 3 4 0.45
            early_exit_delayed 2 4 0.3
            early_exit_delayed 2 4 0.23
            early_exit_delayed 2 4 0.15
            early_exit_delayed 2 4 0.08
            early_exit_delayed 2 4 0.02
            early_exit_delayed 2 4 0.00001
            early_exit_delayed 2 4 0.000002
            early_exit_immediate 3 4 0.7
            early_exit_immediate 2 4 0.5
            early_exit_immediate 2 4 0.45
            early_exit_immediate 2 4 0.35
            early_exit_immediate 2 4 0.25
            early_exit_immediate 2 4 0.1
            early_exit_immediate 2 4 0.03
            early_exit_immediate 2 4 0.0001
        }"
        ;;
    ouro-thinking)
        CB_POLICY="${CB_POLICY:-depth_indexed}"
        CDB_POLICY="${CDB_POLICY:-last_exited}"
        CB_CONFIGS="${CB_CONFIGS-
            4 4
            3 4 last_exited
            2 4 last_exited
            3 3
            2 2
        }"
        CDB_CONFIGS="${CDB_CONFIGS-
            early_exit_delayed 4 4 0.5
            early_exit_delayed 3 4 0.325
            early_exit_delayed 3 4 0.3
            early_exit_delayed 3 4 0.25
            early_exit_delayed 3 4 0.225
            early_exit_delayed 3 4 0.15
            early_exit_delayed 3 4 0.03
            early_exit_delayed 2 4 0.000005
            early_exit_immediate 4 4 0.7
            early_exit_immediate 3 4 0.6
            early_exit_immediate 3 4 0.55
            early_exit_immediate 3 4 0.45
            early_exit_immediate 3 4 0.4
            early_exit_immediate 3 4 0.25
            early_exit_immediate 3 4 0.2
            early_exit_immediate 3 4 0.01
        }"
        ;;
    huginn)
        CB_POLICY="${CB_POLICY:-shared}"
        CDB_POLICY="${CDB_POLICY:-shared}"
        CB_CONFIGS="${CB_CONFIGS-
            16 16
            15 15
            14 14
            13 13
            12 12
            11 11
            10 10
            9 9
        }"
        CDB_CONFIGS="${CDB_CONFIGS-
            early_exit_delayed 16 16 0.02
            early_exit_delayed 15 15 0.1
            early_exit_delayed 11 16 0.06
            early_exit_delayed 11 16 0.1
            early_exit_delayed 11 16 0.14
            early_exit_delayed 11 11 0.18
            early_exit_delayed 10 10 0.1
            early_exit_delayed 9 9 0.1
            early_exit_immediate 16 16 0.02
            early_exit_immediate 15 15 0.08
            early_exit_immediate 13 13 0.02
            early_exit_immediate 11 11 0.06
            early_exit_immediate 11 11 0.14
            early_exit_immediate 10 10 0.1
            early_exit_immediate 11 11 0.18
            early_exit_immediate 9 9 0.1
        }"
        ;;
esac

# Read all entries first, because the evaluation subprocesses would otherwise consume stdin.
mapfile -t cb_configs <<< "${CB_CONFIGS//;/$'\n'}"
mapfile -t cdb_configs <<< "${CDB_CONFIGS//;/$'\n'}"
for config in "${cb_configs[@]}"; do
    read -r prefill steps policy <<< "$config"
    if [[ -n "${prefill:-}" ]]; then
        run_accuracy_eval cb "${policy:-$CB_POLICY}" "$steps" "" "" "$prefill"
    fi
done
for config in "${cdb_configs[@]}"; do
    read -r gate prefill steps threshold <<< "$config"
    if [[ -n "${gate:-}" ]]; then
        run_accuracy_eval cdb "$CDB_POLICY" "$steps" "$gate" "${threshold:-}" "$prefill"
    fi
done
