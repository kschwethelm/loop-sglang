#!/usr/bin/env bash
# Unified verification entrypoint for Loop-SGLang.
#
# Usage:
#   bash scripts/check.sh           # Fast CPU checks: lockfile, pre-commit, non-CUDA pytest
#   bash scripts/check.sh --cpu     # Same as default (composable with flags below)
#   bash scripts/check.sh --cuda    # Fast single-GPU CUDA tests (excludes slow model checks)
#   bash scripts/check.sh --models  # Slow full-checkpoint HF Transformers numerical tests

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
script_path="$script_dir/$(basename -- "${BASH_SOURCE[0]}")"
cd -- "$script_dir/.."

run_cpu=false
run_cuda=false
run_models=false

if [[ $# -eq 0 ]]; then
    run_cpu=true
else
    for arg in "$@"; do
        case "$arg" in
            --cpu) run_cpu=true ;;
            --cuda) run_cuda=true ;;
            --models) run_models=true ;;
            -h|--help)
                sed -n '2,8p' "$script_path"
                exit 0
                ;;
            *)
                echo "Unknown option: $arg" >&2
                exit 2
                ;;
        esac
    done
fi

run_py() {
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        "$@"
    else
        uv run --frozen --extra dev "$@"
    fi
}

if [[ "$run_cpu" == "true" ]]; then
    echo "=== Checking uv.lock ==="
    uv lock --check
    echo "=== Running pre-commit ==="
    run_py pre-commit run --all-files
    echo "=== Running non-CUDA tests ==="
    run_py pytest -m "not cuda" -q tests/
fi

if [[ "$run_cuda" == "true" ]]; then
    nvidia-smi --query-gpu=name --format=csv,noheader || true
    echo "=== Running fast CUDA tests ==="
    run_py pytest -m "cuda and not slow" -q tests/
fi

if [[ "$run_models" == "true" ]]; then
    nvidia-smi --query-gpu=name --format=csv,noheader || true
    echo "=== Running slow HF model numerical tests ==="
    run_py pytest -m "cuda and slow" -q tests/
fi
