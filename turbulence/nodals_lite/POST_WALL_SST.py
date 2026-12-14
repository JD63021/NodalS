#!/usr/bin/env python3
"""Latest checkpoint and native diagnostics; no geometry reconstruction for bend losses."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def latest(case):
    prefix=Path(json.loads(Path(case).read_text())['output']).expanduser().resolve()
    runs=[p for p in prefix.parent.glob(prefix.name+'_*') if (p/'checkpoint.npz').is_file() and (p/'history.json').is_file()]
    if not runs:raise SystemExit('No saved checkpoint for '+str(prefix))
    return max(runs,key=lambda p:(p/'checkpoint.npz').stat().st_mtime)

def main():
    p=argparse.ArgumentParser();p.add_argument('case',nargs='?',default='cases/ahmed25_wall_sst.case');p.add_argument('--run',type=Path);p.add_argument('--force-breakdown',action='store_true');a=p.parse_args()
    run=(a.run or latest(a.case)).resolve();c=json.loads((run/'case.json').read_text());rows=json.loads((run/'history.json').read_text())
    with np.load(run/'checkpoint.npz') as cp:
        it=int(cp['it']);states=cp['adaptive_wall_states'];sd=cp['adaptive_sampling'];tets=len(cp['E']);nodes=len(cp['X'])
    history=[r for r in rows if int(r['it'])<=it];d=next((r for r in reversed(history) if 'dp' in r),{})
    print('RUN',run,'checkpoint',it,'latest live iteration',rows[-1]['it'],'tets',tets,'nodes',nodes)
    print('Case controls:',{k:c.get(k) for k in ('turbulence_model','wall_sampling','stabilization_metric','stabilization_model','wall_quadrature','adaptive_spalding_min_yplus','adaptive_spalding_max_yplus','adaptive_tau_yplus','adaptive_ray_max_m','graddiv','supg','pspg','pressure_rtol','scalar_rtol','flow_relaxation','pressure_relaxation')})
    print('it    wall%    dP%    slope%    dp/rho      y+        flux%       mom rel      cont rel   PCG k/scalar')
    def val(r,k):return float(r.get(k,float('nan')))
    for r in history:
        if 'dp' not in r:continue
        print(f"{r['it']:5d} {val(r,'wall_friction_error_pct'):+8.3f} {val(r,'whole_moody_pct'):+8.3f} {val(r,'developed_moody_pct'):+8.3f} {val(r,'dp'):11.5g} {val(r,'yp'):8.2f} {val(r,'outlet_flux_error_pct'):+12.4e} {val(r,'nonlinear_mom'):12.4e} {val(r,'nonlinear_cont'):12.4e} {r.get('pcg',0):4d} {r.get('k_iterations',0)}/{r.get('tau_iterations',0)}")
    if 'quarter_moody_pct' in d:
        print('Quarter history (wall and pressure errors vs smooth Moody; native wall-state traction):')
        for r in history:
            if 'quarter_moody_pct' in r and (r['it']==1 or r['it']%100==0 or r['it']==it):print(r['it'], 'wall',r.get('quarter_wall_moody_pct'),'pressure',r['quarter_moody_pct'])
        print('Re',d.get('Re'),'Moody',d.get('moody'),'whole wall f',d.get('f_wall'),'slope f',d.get('f_pressure'))
    print('Latest saved diagnostics:',{k:d.get(k) for k in ('it','dp','inlet_flux','outlet_flux','max_face_mean','wall_peak_3point','nonlinear_mom_abs','nonlinear_cont_abs','k_true_rtol','tau_true_rtol','negative_k','negative_tau','tau_limited')})
    phys=states[:,5]>0
    for j,key in [(0,'Spalding'),(1,'Turbulence')]:print(key,'modes:',{i:int(np.count_nonzero(sd[phys,j]==i)) for i in range(4)})
    print('Physical wall sample y+ means (unweighted face average):',dict(low=float(sd[phys,5].mean()),high=float(sd[phys,6].mean()),turbulence=float(sd[phys,7].mean())))
    if len(history):print('Mean production seconds last 50:',float(np.mean([r.get('production_seconds',float('nan')) for r in history[-50:]])))
    with np.load(c['mesh']) as m:body='body_faces' in m;ahmed=body and 'slant_deg' in m and int(m['slant_deg'])==25
    if ahmed:subprocess.run([sys.executable,str(ROOT/'wall_sst/POST_AHMED_AXLES.py'),str(run)],check=True)
    if a.force_breakdown and body:subprocess.run([sys.executable,str(ROOT/'wall_sst/a4_adaptive_forces.py'),str(run)],check=True)
    print('Saved run:',run)
if __name__=='__main__':main()
