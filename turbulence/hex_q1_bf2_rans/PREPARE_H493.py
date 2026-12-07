#!/usr/bin/env python3
from pathlib import Path
import argparse,configparser,hashlib,json
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--run',type=Path);a=p.parse_args()
if a.run:run=a.run.resolve()
else:
 runs=[]
 for r in (root/'results_h447').glob('H492_CHOI180_Y50_TAU_*'):
  try:
   if json.loads((r/'summary.json').read_text())['exit_code']==0:runs.append(r)
  except (OSError,ValueError,KeyError):pass
 if not runs:raise SystemExit('No converged H492 Choi run found; specify --run')
 run=max(runs,key=lambda p:(p/'summary.json').stat().st_mtime)
c=configparser.ConfigParser();c.read(run/'CASE_AT_LAUNCH.case');s=c['pcd']
if s['model']!='tau' or s['inlet_profile']!='mapped_q1':raise ValueError('Not a developed k-tau case')
if hashlib.sha256((root/s['mesh']).read_bytes()).hexdigest()!=json.loads((run/'CHECKPOINT_ID.json').read_text())['mesh_sha256']:raise ValueError('Mesh differs from baseline')
if json.loads((run/'DEVELOPED_INLET_ID.json').read_text())!=json.loads((root/'build_h492/DEVELOPED_INLET_ID.json').read_text()):raise ValueError('Compiled inlet differs from baseline')
s.update(output='results_h447/H493_CHOI180_SUPG_SCHEDULE',restart_from='',tau_scale='1.0',supg_tau_schedule='1.0, 0.5, 0.2, 0.1, 0.05',max_outer='125',checkpoint_interval='25',force_outer_iterations='true',outer_rtol='1e-3',momentum_supg='true',skip_legacy_schur='true')
f=root/'cases/H493_CHOI180_SUPG_SCHEDULE.case'
with f.open('w') as o:c.write(o)
print('BASELINE',run,'\nCASE',f,'\nPSPG fixed at',s.get('pspg_tau_scale','1.0'),'\nEdit supg_tau_schedule (five values).')
