import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
if len(sys.argv)>1:run=Path(sys.argv[1]).resolve()
else:run=max((p for p in (ROOT/'results').glob('sudo90_amg10_*') if (p/'case.json').is_file()),key=lambda p:(p/'case.json').stat().st_mtime)
h=json.loads((run/'history.json').read_text());c=json.loads((run/'case.json').read_text());r=h[-1];d=next(q for q in reversed(h) if 'dp' in q)
print('RUN',run,'last iteration',r['it'],'diagnostics iteration',d['it']);print('Settings:',{k:c.get(k) for k in ('graddiv','supg','pspg','vms_cross_stress','vms_residual_stress','bf3_precision','scalar_reconstruction','nut_projection','amg_rebuild_every','amg_refresh_fine')})
print('it     dP         flux%       mom_abs     cont_abs      PCG    k/tau     prod_s')
for q in h:
    if 'dp' in q:print(f"{q['it']:4d} {q['dp']:11.6g} {q['outlet_flux_error_pct']:+11.3e} {q['nonlinear_mom_abs']:11.3e} {q['nonlinear_cont_abs']:11.3e} {q['pcg']:4d} {q['k_iterations']:3d}/{q['tau_iterations']:<3d} {q['production_seconds']:.4f}")
print('Latest wall shear/Cf/y+',d['wall_model_shear_kinematic'],d['wall_model_cf'],d['yp']);print('Original DD6 it400 reference: dP=27.30758189018211 shear=0.22497416325631264 Cf=0.005996381926640036 y+=52.90615005335474')
print('AMG actual builds:',[q['it'] for q in h if q['amg_rebuilt']]);print('Pressure misses:',sum(q['pressure_misses'] for q in h),'scalar misses:',sum(q['scalar_misses'] for q in h))
w=h[-min(50,len(h)):];print('\nLast',len(w),'iteration mean timing (ms; nested timers not additive):')
for key in ('flow_assembly','g5_bulk_kernel','g5_wall_kernel','schur_and_bc_setup','amg_host_setup','pmis_initial_build','pmis_fine_refresh','simple_device_setup','simple_iterations','simple_native_total','scalar_assembly','k_kernel','tau_kernel','scalar_solve','nut_projection'):
    print(f'{key:28s} {1000*np.mean([q["timing"].get(key,0) for q in w]):10.3f}')
print('Production mean ms',1000*np.mean([q['production_seconds'] for q in w]),'diagnostics mean ms',1000*np.mean([q['diagnostic_seconds'] for q in w]));print('Last field changes',*[r[k] for k in ('flow_change','k_change','tau_change')])
if (run/'checkpoint.npz').is_file():
    from POST_PIPE50 import divergence
    with np.load(c['mesh']) as m,np.load(run/'checkpoint.npz') as cp:
        print('Physical divergence checkpoint iteration',int(cp['it']));divergence(m,cp,c['bf3'])
    print('Original DD6 it400 BF3 RMS=19.9812487 P1-only RMS=12.7187067')
print('Original DD6 it400 Sudo comparison: I0=0.049111195 beta_matched=0.213209 beta_dense=0.202727 normalized_RMSE=0.0363133')
