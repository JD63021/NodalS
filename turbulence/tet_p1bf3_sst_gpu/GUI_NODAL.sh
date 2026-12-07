#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
TAG="${1:-PIPE_NODAL_OMEGA_AVG}"
RUN="${2:-$(find results -maxdepth 1 -type d -name "${TAG}_*" 2>/dev/null | sort | tail -1 || true)}"
[[ -n "$RUN" && -d "$RUN" ]] || { echo "No matching results for $TAG"; exit 1; }
exec python3 solver_tree/solver/tools/nodals_live_monitor.py --log "$RUN/terminal.log" --interval 1
