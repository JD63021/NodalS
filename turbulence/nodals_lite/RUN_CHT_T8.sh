#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -u run_cht_t8.py "${1:-cases/thermal_T8_cht.case}"
