#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u run_general.py "${1:-cases/rotated_coupled_nested_block.case}" "${@:2}"
