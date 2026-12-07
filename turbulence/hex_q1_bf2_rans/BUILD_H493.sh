#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -f build_h492/source/pcd_export.cpp
mkdir -p build_h493/source
cp -a build_h492/source/. build_h493/source/
python3 source/h493_transform.py
${CXX:-g++} -O3 -std=c++17 build_h493/source/pcd_export.cpp -lsuperlu -ldl -o pcd_export_h493
python3 - <<'PY'
from pathlib import Path
s=Path('RUN_H492.py').read_text().replace('RUN_50D_H492.py','RUN_50D_H493.py').replace('RUN_H492.py cases/','RUN_H493.py cases/')
key='runpy.run_path(str(root/'
assert s.count(key)==1
s=s.replace(key,'''# H493 is an independent experiment, not a change to H492.
values=[float(x.strip()) for x in s['supg_tau_schedule'].split(',')]
if len(values)!=5 or values[0]!=1 or any(not 0<=x<float('inf') for x in values):raise ValueError('supg_tau_schedule needs five finite nonnegative numbers; first=1')
if s.getint('max_outer')!=125 or s.getint('checkpoint_interval')!=25 or not s.getboolean('force_outer_iterations') or s.get('restart_from','').strip():raise ValueError('H493 requires 125 forced updates, checkpoint_interval=25 and fresh start')
if not s.getboolean('momentum_supg') or not s.getboolean('skip_legacy_schur'):raise ValueError('H493 requires momentum_supg=true and skip_legacy_schur=true')
os.environ['H493_SUPG_SCHEDULE']=','.join(map(str,values));os.environ['H483_TAU_SCALE']='1.0'
print('H493 SUPG schedule',values,'25 updates each; PSPG fixed',pspg,flush=True)
'''+key)
Path('RUN_H493.py').write_text(s)
s=Path('RUN_50D_H492.py').read_text().replace('pcd_export_h492','pcd_export_h493').replace("'LIVE_H485.py',str(out.resolve())","'LIVE_H493.py',str(out.resolve())")
Path('RUN_50D_H493.py').write_text(s)
PY
printf '%s\n' 'H493 host-only build complete. All five H492 CUDA libraries reused.'
