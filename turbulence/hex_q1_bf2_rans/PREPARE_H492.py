#!/usr/bin/env python3
"""Repeat the exact H491 converged launch configuration from a fresh initial state."""
from pathlib import Path
import argparse,configparser,json,hashlib
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path);a=p.parse_args()
if a.run:run=a.run.resolve()
else:
    runs=[]
    for r in (root/'results_h447').glob('H491_CHOI180_Y50_TAU_*'):
        try:
            summary=json.loads((r/'summary.json').read_text())
            if summary['exit_code']==0 and (r/'CASE_AT_LAUNCH.case').is_file():runs.append(r)
        except (OSError,ValueError,KeyError):pass
    if not runs:raise SystemExit('No converged H491 launch found; specify --run /path/to/your successful H491 run')
    run=max(runs,key=lambda r:(r/'summary.json').stat().st_mtime)
c=configparser.ConfigParser();c.read(run/'CASE_AT_LAUNCH.case');s=c['pcd']
assert s['model']=='tau' and s['inlet_profile']=='mapped_q1','Not the developed k-tau Choi case'
mesh=root/s['mesh'];digest=hashlib.sha256(mesh.read_bytes()).hexdigest()
assert json.loads((run/'CHECKPOINT_ID.json').read_text())['mesh_sha256']==digest,'Mesh has changed since baseline'
identity=json.loads((run/'DEVELOPED_INLET_ID.json').read_text());current=json.loads((root/'build_h491/DEVELOPED_INLET_ID.json').read_text());assert identity==current,'Current compiled inlet differs from this baseline; select matching baseline or restore original H491 inlet build'
s['output']='results_h447/H492_CHOI180_Y50_TAU';s['restart_from']='';s['skip_legacy_schur']='true';s['outer_rtol']='1e-3';s['force_outer_iterations']='false'
f=root/'cases/H492_CHOI180_Y50_TAU.case'
with f.open('w') as o:c.write(o)
(root/'H492_BASELINE.txt').write_text(str(run)+'\n')
print('BASELINE',run);print('CASE',f);print('SUPG',s.get('tau_scale','1'),'PSPG',s.get('pspg_tau_scale','1'),'outer_rtol',s['outer_rtol']);print('Mesh and compiled inlet identity match; fresh start, all other settings copied.')
