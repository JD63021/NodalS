#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -u RUN_SUDO_S3_FULL.py "${1:-cases/sudo90_s3_full.case}"
