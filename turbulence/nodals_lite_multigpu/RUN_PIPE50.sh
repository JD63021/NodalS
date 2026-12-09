#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CASE="${1:-cases/pipe50_re1m_y150.case}"
OUT=$(python - "$CASE" <<'PY'
import json,pathlib,sys,datetime
c=json.loads(pathlib.Path(sys.argv[1]).read_text());out=pathlib.Path(c['output']+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);c['output']=str(out);(out/'launch.case').write_text(json.dumps(c,indent=2));print(out)
PY
)
echo "Run directory: $OUT"
set +e
python -u run_general.py "$OUT/launch.case" 2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
set -e
if [[ "$rc" == 3 && -f "$OUT/result.json" ]]; then
  echo 'Iteration limit reached without satisfying all nonlinear convergence criteria. Results saved.'
  exit 0
fi
exit "$rc"
