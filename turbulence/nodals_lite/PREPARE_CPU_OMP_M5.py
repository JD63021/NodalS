#!/usr/bin/env python3
"""Copy M4 case; preserve mesh/physics/initialization; choose M5 settings."""
import argparse, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'cases/cpu_omp_m4_pipe50_re10m.case'
DEST=ROOT/'cases/cpu_omp_m5_pipe50_re10m.case'
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--output-case',type=Path,default=DEST);p.add_argument('--force',action='store_true');a=p.parse_args()
    if a.output_case.exists() and not a.force:
        print('Existing editable case retained:',a.output_case);return
    cfg=json.loads(a.source.read_text());old=dict(cfg)
    cfg.update(backend='cpu',pressure_rtol=.1,scalar_rtol=.1,amg_backend='legacy',amg_refresh='cached',amg_rebuild_every=10,amg_smoother='l1jacobi',amg_l1_omega=1.,output=str(ROOT/'results/cpu_omp_m5_pipe50_re10m'),outer_maxiter=400,fixed_iterations=True,fixed_run_outputs=True,report_every=10,checkpoint_every=100)
    # Start from the same iteration-zero field as M4, not its converged solution.
    cfg.pop('restart_checkpoint',None)
    a.output_case.parent.mkdir(parents=True,exist_ok=True)
    a.output_case.write_text(json.dumps(cfg,indent=2)+'\n')
    changed={k:{'M4':old.get(k),'M5':cfg.get(k)} for k in sorted(set(old)|set(cfg)) if old.get(k)!=cfg.get(k)}
    a.output_case.with_suffix('.changes.json').write_text(json.dumps(changed,indent=2)+'\n')
    print('M5 case:',a.output_case,'\nChanges:',json.dumps(changed,indent=2))
if __name__=='__main__':main()
