#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
RUN=$(python - <<'PY'
from pathlib import Path
print(max((p.resolve() for p in Path('results').glob('sudo90_amg10_*') if (p/'history.json').is_file()),key=lambda p:(p/'case.json').stat().st_mtime))
PY
)
python POST_SUDO_AMG10.py "$RUN"
bash "$HOME/Downloads/NODALS_DD6_BLOCK/POST_SUDO90_DD6.sh" --run "$RUN" "$@"
