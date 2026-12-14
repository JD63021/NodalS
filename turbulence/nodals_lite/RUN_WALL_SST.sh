#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -u wall_sst/run_wall_sst.py "${1:-cases/ahmed25_wall_sst.case}"
