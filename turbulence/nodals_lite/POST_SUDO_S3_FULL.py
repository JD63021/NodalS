import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
if len(sys.argv)>1:run=Path(sys.argv[1]).resolve()
else:run=max((p for p in (ROOT/'results').glob('sudo90_s3_full_*') if (p/'case.json').is_file()),key=lambda p:(p/'case.json').stat().st_mtime)
h=json.loads((run/'history.json').read_text());c=json.loads((run/'case.json').read_text());r=h[-1];d=next(q for q in reversed(h) if 'dp' in q)
print('RUN',run,'last iteration',r['it'],'diagnostics iteration',d['it']);print('Settings:',{k:c.get(k) for k in ('graddiv','supg','pspg','vms_cross_stress','vms_residual_stress','bf3_precision','wall_profile','scalar_reconstruction','scalar_execution','nut_projection','pressure_cache_p1','pressure_cache_p2','amg_rebuild_every','amg_refresh_fine')})
print('it     dP         flux%       mom_abs     cont_abs      PCG    k/tau     prod_s')
for q in h:
    if 'dp' in q:print(f"{q['it']:4d} {q['dp']:11.6g} {q['outlet_flux_error_pct']:+11.3e} {q['nonlinear_mom_abs']:11.3e} {q['nonlinear_cont_abs']:11.3e} {q['pcg']:4d} {q['k_iterations']:3d}/{q['tau_iterations']:<3d} {q['production_seconds']:.4f}")
print('Latest wall shear/Cf/y+',d['wall_model_shear_kinematic'],d['wall_model_cf'],d['yp']);print('Original DD6 it400 reference: dP=27.30758189018211 shear=0.22497416325631264 Cf=0.005996381926640036 y+=52.90615005335474')
print('AMG actual builds:',[q['it'] for q in h if q['amg_rebuilt']]);print('Pressure misses:',sum(q['pressure_misses'] for q in h),'scalar misses:',sum(q['scalar_misses'] for q in h))
w=h[-min(50,len(h)):];print('\nLast',len(w),'iteration mean timing (ms; nested timers not additive):')
for key in ('flow_assembly','static_flow_add','flow_native_alloc','flow_native_upload_zero','flow_native_download','g5_bulk_kernel','g5_wall_kernel','bf3_volume_only','wall_state_fp64','wall_traction_fp64','host_free_bc','host_nodal_blocks','nodal_extract','g4a_kernel','host_schur_stage','schur_and_bc_setup','amg_host_setup','pmis_initial_build','pmis_fine_refresh','simple_device_setup','simple_iterations','simple_native_total','scalar_assembly','k_assembly_total','k_kernel','k_interior_kernel','k_wall_kernel','tau_assembly_total','tau_kernel','tau_interior_kernel','tau_wall_kernel','scalar_solve','nut_projection'):
    print(f'{key:28s} {1000*np.mean([q["timing"].get(key,0) for q in w]):10.3f}')
print('Production mean ms',1000*np.mean([q['production_seconds'] for q in w]),'diagnostics mean ms',1000*np.mean([q['diagnostic_seconds'] for q in w]));print('Last field changes',*[r[k] for k in ('flow_change','k_change','tau_change')])
print('P1/P2 total builds and hits:',{key:sum(q['timing'].get(key,0) for q in h) for key in ('pressure_p1_builds','pressure_p1_hits','pressure_p2_builds','pressure_p2_hits')})
if c['backend']=='gpu':
    expected=list(range(1,r['it']+1,c['amg_rebuild_every'])) if c.get('amg_rebuild_every',0)>0 else None
    actual=[q['it'] for q in h if q['amg_rebuilt']]
    print('Expected AMG schedule matches:',actual==expected if expected is not None else 'not checked')
    for rebuilt in (False,True):
        group=[q for q in w if q['amg_rebuilt']==rebuilt]
        if group:print('Last window', 'AMG rebuild' if rebuilt else 'AMG reuse', 'n=',len(group),'mean production ms=',1000*np.mean([q['production_seconds'] for q in group]))
    with np.load(c['mesh']) as mesh:
        ne=len(mesh['E'])
    peak=max(q.get('peak_native_buffer_bytes',0) for q in h)
    print('Peak tracked GPU MB',peak/1e6,'MB per million tets',peak/ne,'retained host pressure cache MB',r.get('pressure_cache_bytes',0)/1e6)
    print('Tracked GPU memory is not total process VRAM.')
    if ne==455030 and len(w)==50 and r['it']==400:
        mean=1000*np.mean([q['production_seconds'] for q in w]); print('Previous full AMG10 last-50 production ms=698.226861; new speedup=',698.226861/mean,'reduction %=',100*(1-mean/698.226861))
        for key,old in [('dp',27.3096),('wall_model_shear_kinematic',0.224981337938587),('wall_model_cf',0.005996573158088554),('yp',52.906909792552)]:
            print('Previous serial AMG10 comparison',key,'old=',old,'new=',d[key],'change %=',100*(d[key]/old-1))
        print('Previous serial AMG10: mom_abs=5.584e-6 cont_abs=1.444e-8 BF3 RMS=19.981429 P1 RMS=12.7186289 I0=0.049111212 beta_matched=0.213207 RMSE=0.0363127')
if (run/'checkpoint.npz').is_file():
    from POST_PIPE50 import divergence
    with np.load(c['mesh']) as m,np.load(run/'checkpoint.npz') as cp:
        print('Physical divergence checkpoint iteration',int(cp['it']));divergence(m,cp,c['bf3'])
    print('Original DD6 it400 BF3 RMS=19.9812487 P1-only RMS=12.7187067')
print('Original DD6 it400 Sudo comparison: I0=0.049111195 beta_matched=0.213209 beta_dense=0.202727 normalized_RMSE=0.0363133')
