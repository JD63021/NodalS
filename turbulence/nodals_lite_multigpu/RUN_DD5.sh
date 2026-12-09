#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
casefile=${1:-cases/shellsphere_dd5.case}
if (($#)); then shift; fi
python -u DD5.py "$casefile" "$@"
