#!/usr/bin/env python3
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else max((p for p in (ROOT/'bench_results').glob('*') if all((p/n/'result.json').is_file() for n in ('baseline','p1','p2','both'))),key=lambda p:p.stat().st_mtime)
names=('baseline','p1','p2','both');d=[json.loads((out/n/'result.json').read_text()) for n in names]
print('\nBENCHMARK:',out,'backend',d[0]['backend'],'tets',d[0]['tets'],'nodes',d[0]['nodes'],'source iteration',d[0].get('source_iteration'))
print('Subtimers overlap; seconds except denominator build/hit counts. Compare warm cycle 2.')
keys=['static_flow_setup','flow_assembly','static_flow_add','flow_native_alloc','flow_native_upload_zero','flow_native_kernel','g5_bulk_kernel','g5_wall_kernel','bf3_volume_only','wall_state_fp64','wall_traction_fp64','flow_native_download','host_free_bc','host_nodal_blocks','nodal_extract','g4a_alloc','g4a_upload','g4a_kernel','g4a_download','host_schur_stage','host_color_pack','schur_and_bc_setup','amg_host_setup','pmis_initial_build','simple_device_setup','simple_iterations','simple_native_total','scalar_assembly','k_assembly_total','k_alloc_upload','k_kernel','k_download','tau_assembly_total','tau_alloc_upload','tau_kernel','tau_download','host_scalar_bc','scalar_solve','nut_projection','nut_alloc_upload','nut_kernel','nut_download','nut_den_builds','nut_den_cache_hits','pressure_p1_builds','pressure_p1_hits','pressure_p2_builds','pressure_p2_hits','production']
print(f'{"stage":27s} '+''.join(f'{n+" cycle1 / cycle2":>28s}' for n in names)+'  speedup vs baseline')
for key in keys:
    v=[[c['seconds'] if key=='production' else c['timing'].get(key,0.) for c in a['cycle_timings']] for a in d]
    if key!='production' and max(max(x) for x in v)==0:continue
    if key in ('nut_den_builds','nut_den_cache_hits','pressure_p1_builds','pressure_p1_hits','pressure_p2_builds','pressure_p2_hits'):
        print(f'{key:27s} '+''.join(f'{x[0]:13.0f}/{x[1]:13.0f}' for x in v));continue
    print(f'{key:27s} '+''.join(f'{x[0]:13.6f}/{x[1]:13.6f}' for x in v)+''.join(f'{v[0][1]/x[1] if x[1] else float("nan"):10.3f}x' for x in v[1:]))
for name,a in zip(names,d):
    print(name,'warm wall/bulk tets',[a['cycle_timings'][-1]['timing'].get(k,0) for k in ('g5_wall_cells','g5_bulk_cells')],'peak tracked MB',a['peak_native_buffer_bytes']/1e6,'total SIMPLE',a['total_simple'],'dp',a['dp'],'flux%',a['outlet_flux_error_pct'],'nonlinear residuals',a['final_mom_rtol'],a['final_cont_rtol'],'diagnostics seconds',a['timing'].get('diagnostics'))
    for h in json.loads((out/name/'history.json').read_text()):print('  cycle',h['it'],'PCG/k/tau',h['pcg'],h['k_iterations'],h['tau_iterations'],'true linear rel',h['pressure_true_rtol'],h['k_true_rtol'],h['tau_true_rtol'])
for name in names[1:]:
    with np.load(out/'baseline/checkpoint.npz') as a,np.load(out/name/'checkpoint.npz') as b:
        errors={k:float(np.linalg.norm(a[k]-b[k])/max(np.linalg.norm(a[k]),1e-30)) for k in ('u','p','k','tau','nut')};print(name,'final relative L2 differences vs baseline:',errors)
        print('Provisional field agreement (max < 1e-4):',max(errors.values())<1e-4)
print('Warm preparation summary (ms):')
for name,a in zip(names,d):
    t=a['cycle_timings'][-1]['timing'];print(name,'BC',round(1000*t['host_free_bc'],3),'nodal extraction',round(1000*t['nodal_extract'],3),'nodal total',round(1000*t['host_nodal_blocks'],3),'Schur',round(1000*t['host_schur_stage'],3),'combined',round(1000*t['schur_and_bc_setup'],3),'production',round(1000*a['cycle_timings'][-1]['seconds'],3),'cache MB',a.get('pressure_cache_bytes',0)/1e6,'host peak MiB',a.get('host_peak_rss_kib',0)/1024)
print('Two-cycle benchmark, not a convergence test. Audit mode includes reference recomputation and is not a speed benchmark.')
