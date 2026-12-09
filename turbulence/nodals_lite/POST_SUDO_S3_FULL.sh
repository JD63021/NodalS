#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
RUN=$(python - <<'PY'
from pathlib import Path
print(max((p.resolve() for p in Path('results').glob('sudo90_s3_full_*') if (p/'history.json').is_file()),key=lambda p:(p/'case.json').stat().st_mtime))
PY
)
python POST_SUDO_S3_FULL.py "$RUN"
if [[ -d "$HOME/Downloads/NODALS_DD6_BLOCK/sudo90/reference" ]]; then
    PYTHON=python
    if ! "$PYTHON" -c 'import vtk, numpy, matplotlib' 2>/dev/null; then
        PYTHON="$HOME/venvs/foam-post/bin/python"
    fi
    if "$PYTHON" -c 'import vtk, numpy, matplotlib' 2>/dev/null; then
        "$PYTHON" PLOT_SUDO_S3_FULL.py --run "$RUN" "$@"
    else
        echo 'Optional Sudo plots unavailable: install vtk, numpy, matplotlib in postprocessing environment.'
    fi
else
    echo 'Optional Sudo reference files unavailable: numeric diagnostics above are complete.'
fi
