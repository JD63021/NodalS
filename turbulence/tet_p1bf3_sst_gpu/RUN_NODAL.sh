#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
CASE="${1:-PIPE_NODAL_OMEGA_AVG.case}"
CASE=$(realpath "$CASE")
TAG=$(basename "$CASE" .case)
BIN="$PWD/solver_tree/source/turbulence/sst_gpu_v2/source/puretet_profile5_eq5_hxt5b/nodals_hxt5b_fp64_graddiv_blocklu"
[[ -x "$BIN" ]] || { echo 'Compile once using bash COMPILE.sh'; exit 1; }
OUT="$PWD/results/${TAG}_$(date +%Y%m%d_%H%M%S_%N)"
mkdir -p "$OUT"; cp "$CASE" "$OUT/CASE_AT_LAUNCH.case"
printf 'RUN=%s\n' "$OUT"
exec python3 -u solver_tree/solver/nodals.py run --case "$CASE" --binary "$BIN" --output "$OUT"
