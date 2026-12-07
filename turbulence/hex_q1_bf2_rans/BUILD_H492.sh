#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -f build_h491/source/pcd_export.cpp
test -f build_h491/DEVELOPED_INLET_ID.json
mkdir -p build_h492/source
cp -a build_h491/source/. build_h492/source/
cp build_h491/DEVELOPED_INLET_ID.json build_h492/DEVELOPED_INLET_ID.json
python3 source/h492_transform.py
${CXX:-g++} -O3 -std=c++17 build_h492/source/pcd_export.cpp -lsuperlu -ldl -o pcd_export_h492
# Reuse all five compiled H491 libraries, including the exact mapped inlet in libh491_aux.
python3 - <<'PY'
from pathlib import Path
s=Path('RUN_H491.py').read_text().replace('RUN_50D_H491.py','RUN_50D_H492.py').replace('build_h491/DEVELOPED_INLET_ID.json','build_h492/DEVELOPED_INLET_ID.json').replace('RUN_H491.py cases/','RUN_H492.py cases/').replace('H491_BACKEND','H492_BACKEND')
# H491 auxiliary library remains unchanged; check its inlet identity as well.
s=s.replace("if profile=='mapped_q1':", "if profile=='mapped_q1':\n if (root/'build_h491/DEVELOPED_INLET_ID.json').read_bytes()!=(root/'build_h492/DEVELOPED_INLET_ID.json').read_bytes():raise ValueError('H491 auxiliary inlet changed; rebuild H492 driver')")
Path('RUN_H492.py').write_text(s)
s=Path('RUN_50D_H491.py').read_text().replace('pcd_export_h491','pcd_export_h492').replace('build_h491/DEVELOPED_INLET_ID.json','build_h492/DEVELOPED_INLET_ID.json')
# Record observed wall-clock startup separately from first native PCD solve.
s=s.replace('   say(line.rstrip())','''   say(line.rstrip())
   if line.startswith('H44_OUTER ') and not res and not (out/'H492_STARTUP.json').exists():
    (out/'H492_STARTUP.json').write_text(json.dumps({'first_outer_seconds':time.perf_counter()-start},indent=2))
   if line.startswith('PCD_FGMRES ') and not res:
    p=out/'H492_STARTUP.json'; d=json.loads(p.read_text()) if p.exists() else {};d['first_pcd_complete_seconds']=time.perf_counter()-start;p.write_text(json.dumps(d,indent=2))''')
Path('RUN_50D_H492.py').write_text(s)
PY
printf '%s\n' 'H492 build complete: only host driver rebuilt; native CUDA libraries unchanged.'
