#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
if [[ ${1:-} == --run ]]; then exec python wall_sst/a9_live_monitor.py --run "$2"; fi
casefile=${1:-cases/ahmed25_wall_sst.case}
casefile=$(realpath "$casefile")
# Monitor selects by prefix relative to solver root, not the wall_sst module.
run=$(python - "$casefile" <<'PY'
import json,sys
from pathlib import Path
p=Path(json.loads(Path(sys.argv[1]).read_text())['output']).expanduser().resolve()
a=[r for r in p.parent.glob(p.name+'_*') if (r/'case.json').exists()]
if not a:raise SystemExit('No matching run')
print(max(a,key=lambda r:r.stat().st_mtime))
PY
)
exec python wall_sst/a9_live_monitor.py --run "$run"
