#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
TAG="${1:-PIPE_NODAL_TAU_RE10M_AVG}"
RUN="${2:-$(find results -maxdepth 1 -type d -name "${TAG}_*" 2>/dev/null | sort | tail -1 || true)}"
[[ -n "$RUN" && -d "$RUN" ]] || { echo "No matching results for $TAG"; exit 1; }
echo "RUN=$RUN"
python3 POST_PIPE_NODAL_F2.py "$RUN"
# Preserve the original quarter, scalar, leakage and timing diagnostics.
# Skip the known incorrect whole-pipe wall/y+ table. Label raw native fields.
bash POST_NODAL.sh "$TAG" "$RUN" | awk '
/==== WHOLE PIPE: MOODY ERRORS/ {skip=1; next}
/==== SEGMENT-WISE MOODY ERRORS/ {skip=0}
!skip {if (/^NODALS_PIPE50_MOODY /) print "RAW NATIVE (legacy wallModelDarcy/wallYPlusMean/wallErrorPct not valid for this centroid audit):"; print}
'
