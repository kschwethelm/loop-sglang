#!/usr/bin/env bash
# Run the CUDA-marked pytest suite. It needs a GPU.
# CPU tests run anywhere with: uv run pytest -m "not cuda"
#
# Usage:
#   bash experiments/pytest_cuda.sh
#   PYTEST_ARGS="tests/core -k cdb" bash experiments/pytest_cuda.sh

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

nvidia-smi --query-gpu=name --format=csv,noheader || true
# PYTEST_ARGS is split into separate pytest arguments.
# shellcheck disable=SC2086
uv run --frozen --extra dev pytest -m cuda -q ${PYTEST_ARGS:-}
