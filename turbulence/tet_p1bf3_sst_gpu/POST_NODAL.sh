#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
TAG="${1:-PIPE_NODAL_OMEGA_AVG}"
RUN="${2:-$(find results -maxdepth 1 -type d -name "${TAG}_*" 2>/dev/null | sort | tail -1 || true)}"
[[ -n "$RUN" && -d "$RUN" ]] || { echo "No matching results for $TAG"; exit 1; }
if [[ "$TAG" == PIPE_* ]]; then
  bash POST_TAU_RE1M.sh baseline "$RUN"
else
  echo "RUN=$RUN"
  grep 'NODALS_GPU_MONO_VANKA it=' "$RUN/terminal.log" | tail -1 || true
fi
LOG="$RUN/terminal.log"
[[ -f "$LOG" ]] || exit 0
printf '\n===== NODAL TANGENCY / M4 / FP32 VANKA CONFIG =====\n'
grep -m1 '^NODALS_NODAL_TANGENCY method=' "$LOG" || true
grep '^NODALS_NODAL_TANGENCY_M4 ' "$LOG" || true
grep -m1 '^NODALS_GPU_VANKA_PATCH_PRECISION' "$LOG" || true
grep -m1 '^NODALS_GPU_VANKA_MATRIXFREE' "$LOG" || true
printf '\n===== FULL WALL TRACE LEAKAGE HISTORY =====\n'
grep '^NODALS_NODAL_TANGENCY_AUDIT ' "$LOG" || true
printf '\n===== LATEST INDEPENDENT PHYSICAL FLUX / DIVERGENCE =====\n'
grep '^STAGE22D4C_WALL .*phase=CORRECTED' "$LOG" | tail -1 || true
grep '^STAGE22D4C_MASS ' "$LOG" | tail -1 || true
grep '^NODALS_FULL_GRAD_DIV_AUDIT ' "$LOG" | tail -1 || true
printf '\n===== TIMING =====\n'
grep '^NODALS_SST_G2_FIXED10_TIMING ' "$LOG" | tail -1 || true
