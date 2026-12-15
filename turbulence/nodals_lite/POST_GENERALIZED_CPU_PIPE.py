#!/usr/bin/env python3
"""Latest run, whole/quarter Darcy friction errors, pressure drops and forces."""
import argparse,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def latest(case):
    c=json.loads(case.read_text());p=(ROOT/Path(c['output']).expanduser()).resolve()
    return max((r for r in p.parent.glob(p.name+'_*') if (r/'history.json').is_file()),key=lambda r:r.name)
def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,default=ROOT/'cases/generalized_cpu_pipe50_re10000_nr4_nz64.case');p.add_argument('--run',type=Path);a=p.parse_args()
    run=a.run or latest(a.case);cfg=json.loads((run/'case.json').read_text());rows=json.loads((run/'history.json').read_text())
    print('Run:',run,'graddiv=',cfg['graddiv'],'wall sampling=',cfg['wall_sampling'])
    print('it       wall%       whole%      slope%        flux%      centroid y+       mom       cont      cycle s')
    for r in rows:
        if 'whole_moody_pct' not in r:continue
        print(f"{r['it']:5d} {r['wall_friction_error_pct']:11.4f} {r['whole_moody_pct']:11.4f} {r['developed_moody_pct']:11.4f} {r['outlet_flux_error_pct']:12.3e} {r['yp']:13.3f} {r.get('nonlinear_mom',float('nan')):10.3e} {r.get('nonlinear_cont',float('nan')):10.3e} {r['production_seconds']:9.3f}")
    hist=[r for r in rows if 'quarter_moody_pct' in r]
    print('\nQuarter-wise pressure Moody error [%] and wall Moody error [%]')
    for r in hist:
        if r['it']%100==0 or r is hist[-1]:print(r['it'], 'pressure',np.round(r['quarter_moody_pct'],4),'wall',np.round(r['quarter_wall_moody_pct'],4))
    if hist:
        r=hist[-1]
        with np.load(cfg['mesh']) as m:
            L=float(m['section_s'][-1]);D=float(m['diameter'])
            P=np.interp(np.linspace(0,L,5),m['section_s'],r['pmean'])*cfg['density']
        Ub=r['Re']*cfg['nu']/D; ref=r['moody']*(L/4/D)*cfg['density']*Ub**2/2
        print('\nRe=',r['Re'],'Moody=',r['moody'],'reference quarter deltaP [Pa]=',ref)
        print('range [D]          deltaP Pa        reference Pa       error %')
        for j,dp in enumerate(-np.diff(P)):
            print(f'{j*12.5:5.1f}–{(j+1)*12.5:5.1f} {dp:16.8g} {ref:16.8g} {100*(dp/ref-1):12.5f}')
        print('whole deltaP [Pa]',r['dp']*cfg['density'],'reference',4*ref)
        print('Ports:',json.dumps(r.get('ports',{}),indent=2))
    force=next((r for r in reversed(rows) if 'wall_patches' in r),None)
    if force:print('Wall forces at',force['it'],json.dumps(force['wall_patches'],indent=2),'Sampling:',json.dumps(force.get('adaptive_sampling',{}),indent=2))
    if (run/'result.json').exists():
        result=json.loads((run/'result.json').read_text());print('Converged:',result['converged'],'iterations:',result['steps'])
if __name__=='__main__':main()
