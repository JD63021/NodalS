import json,pathlib,sys,numpy as np
root=pathlib.Path(__file__).resolve().parent
paths=sorted((root/'results').glob('*/result.json'))
for p in paths:
 d=json.loads(p.read_text());h=json.loads((p.parent/'history.json').read_text());print(f'\n{p.parent.name} {d["backend"]} {d["mode"]} tets={d["tets"]} outer={d["steps"]} field/residual criterion pass={d["converged"]} seconds={d["seconds"]:.3f}');print(f'dP={d["dp"]:.8g} y+={d["yp"]:.4g} wall face-mean normal={d["max_face_mean"]:.3e} outlet flux error={d["outlet_flux_error_pct"]:+.3e}%');print(f'global mom={d["final_mom_rtol"]:.3e} cont={d["final_cont_rtol"]:.3e} SIMPLE={d["total_simple"]} misses={d["inner_misses"]} PCG={d["total_pcg"]} pressure misses={d["pressure_misses"]} scalar misses={d["scalar_misses"]}');print('peak native buffers MB:',d['peak_native_buffer_bytes']/1e6,'timings:',d['timing'])
 if 'moody' in d:
  f=d['moody'];print(f'Moody={f:.8f}; wall error={100*(d["f_wall"]/f-1):+.4f}%; developed error={100*(d["f_pressure"]/f-1):+.4f}%; whole error={d["whole_moody_pct"]:+.4f}%');print('quarter errors:',d['quarter_moody_pct']);print('it wall Moody% whole Moody% developed Moody% frozen mom cont inner it')
  for r in h:
   if 'f_wall' in r and (r['it']==1 or r['it']%10==0 or r['it']==d['steps']):print(r['it'],f'{100*(r["f_wall"]/f-1):+.4f}',f'{r["whole_moody_pct"]:+.4f}',f'{100*(r["f_pressure"]/f-1):+.4f}',f'{r["simple_mom"]:.3e}',f'{r["simple_cont"]:.3e}',r['simple_iterations'])
for mode in ['coupled','segregated']:
 for sched in ['nested_block','single_cycle_block']:
  a=root/'results'/f'straight_{mode}_{sched}';b=root/'results'/f'rotated_{mode}_{sched}'
  for suffix in ['', '_cpu']:
   pa=pathlib.Path(str(a)+suffix)/'result.json';pb=pathlib.Path(str(b)+suffix)/'result.json'
   if pa.exists() and pb.exists():
    da=json.loads(pa.read_text());db=json.loads(pb.read_text());print(f'ROTATION {mode} {sched} {suffix or "gpu"}: dP relative={abs(db["dp"]/da["dp"]-1):.3e}; wall relative={abs(db["f_wall"]/da["f_wall"]-1):.3e}')
