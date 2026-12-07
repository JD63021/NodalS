#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
# Optional argument selects a particular run; default is newest matching timestamp.
case "${1:-tau}" in tau) TAG=TAU;; baseline) TAG=OMEGA_KRYLOV;; *) echo "usage: $0 [tau|baseline] [run-dir]" >&2; exit 2;; esac
RUN=${2:-$(find results -maxdepth 1 -type d -name "RE1M_${TAG}_*" | sort | tail -1)}
if [[ -z "$RUN" || ! -d "$RUN" ]]; then echo 'No matching Re1M scalar run found.' >&2; exit 1; fi
echo "RUN=$RUN"
LOG="$RUN/terminal.log"
CSV="$RUN/pipe50_moody.csv"
if [[ ! -f "$LOG" ]]; then echo 'Terminal log not available yet.'; exit 0; fi
printf '\n================ INLET AND WALL DISTANCE ================\n'
grep -m 1 'STAGE27_DG_PROFILE=' "$LOG" || true
grep -m 1 'STAGE23B_INLET_FLOW' "$LOG" || true
grep -m 1 'SST_WALL_DISTANCE_RUNTIME' "$LOG" || true
printf '\n================ GRAD-DIV CONFIGURATION ================\n'
grep -m 1 'NODALS_FULL_GRAD_DIV' "$LOG" || true
printf '\n================ WHOLE PIPE: MOODY ERRORS (%%) ================\n'
if [[ -s "$CSV" ]]; then
awk -F, '
function fmt(x) {return x == "" ? "N/A" : sprintf("%+.3f",x)}
BEGIN {printf "%8s %12s %12s %12s %12s %12s %10s\n", "Iter","Wall","Applied","Pressure","P-slope","Moody","y+"}
NR>1 && NF>=12 {printf "%8d %12s %12s %12s %12s %12.7f %10.2f\n", $1,fmt($7),fmt($8),fmt($9),fmt($10),$6,$12}
' "$CSV"
else echo 'Whole-pipe CSV not available yet.'; fi
printf '\n================ SEGMENT-WISE MOODY ERRORS (%%) ================\n'
grep -A 5 '===== PIPE QUARTER MOODY ERRORS:' "$LOG" || echo 'No quarter reports available yet.'
printf '\n================ LATEST DIVERGENCE DIAGNOSTICS ================\n'
grep 'NODALS_PIPE50_MOODY it=' "$LOG" | tail -1 || true
printf '\n================ LATEST MONOLITHIC SOLVER DIAGNOSTICS ================\n'
grep 'NODALS_GPU_MONO_VANKA it=' "$LOG" | tail -1 || true

printf '\n================ SCALAR CONFIGURATION / TAU DIAGNOSTICS ================\n'
grep -m1 'NODALS_RECIPROCAL_TAU_CONFIG' "$LOG" || true
grep 'NODALS_RECIPROCAL_TAU_STATS' "$LOG" || true
printf '\n================ LATEST POSITIVITY / ACCEPTED RESIDUAL ================\n'
grep 'NODALS_RECIPROCAL_TAU it=' "$LOG" | tail -20 || true
printf '\n================ LATEST SCALAR KRYLOV RESIDUALS ================\n'
grep 'NODALS_HXT5E_FGMRES label=k ' "$LOG" | tail -5 || true
grep 'NODALS_HXT5E_FGMRES label=omega ' "$LOG" | tail -5 || true
grep 'NODALS_OMEGA_STRONG_VERIFY' "$LOG" | tail -1 || true
grep 'NODALS_SST_RESIDUALS it=' "$LOG" | tail -1 || true
