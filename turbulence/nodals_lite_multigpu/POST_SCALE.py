import json,pathlib,sys,numpy as np
root=pathlib.Path(__file__).resolve().parent
runs=sorted((root/'scaling').glob('*')) if (root/'scaling').exists() else []
if not runs:raise SystemExit('No scaling data yet')
r=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else runs[-1];data=[json.loads(p.read_text()) for p in r.glob('*/result.json')];print('Benchmark:',r)
print('mode          cells  nodes cycles PCG  native_MB  MB/Mtet  host_RSS_MB  mesh_s  wall_dist_s  pattern_s  assembly_s  SchurBC_s  AMGhost_s  pack_s  device_setup_s  SIMPLE_s  scalar_s  total_loop_s')
for mode in ['coupled','segregated']:
 ds=sorted([d for d in data if d['mode']==mode],key=lambda d:d['tets']);
 for d in ds:
  t=d['timing'];mb=d['peak_native_buffer_bytes']/1e6;n=d['tets'];print(f'{mode:12} {n:7d} {d["nodes"]:6d} {d["total_simple"]:6d} {d["total_pcg"]:4d} {mb:10.3f} {mb*1e6/n:9.2f} {d["host_peak_rss_kib"]*1024/1e6:11.2f} {d["mesh_seconds"]:7.4f} {d["wall_distance_seconds"]:11.4f} {d["pattern_seconds"]:9.4f} {t["flow_assembly"]:10.4f} {t["schur_and_bc_setup"]:10.4f} {t["amg_host_setup"]:9.4f} {t["packing"]:7.4f} {t["simple_device_setup"]:14.4f} {t["simple_iterations"]:9.4f} {t["scalar_assembly"]+t["scalar_solve"]+t["nut_projection"]:9.4f} {d["loop_seconds"]:12.4f}')
 if len(ds)>1:
  d0,d1=ds[0],ds[-1];ratio=d1['tets']/d0['tets'];print(' endpoint exponents (1 = linear; GPU launch overhead can make small cases sublinear):', {k:round(np.log(v1/v0)/np.log(ratio),3) for k,v0,v1 in [('native_memory',d0['peak_native_buffer_bytes'],d1['peak_native_buffer_bytes']),('SIMPLE',d0['timing']['simple_iterations'],d1['timing']['simple_iterations']),('setup',sum(d0['timing'][k] for k in ('schur_and_bc_setup','amg_host_setup','packing','simple_device_setup')),sum(d1['timing'][k] for k in ('schur_and_bc_setup','amg_host_setup','packing','simple_device_setup'))),('loop',d0['loop_seconds'],d1['loop_seconds'])] if v0>0 and v1>0})
print('Native MB = peak simultaneous tracked Buf allocations (GPU device allocations in GPU mode); excludes CUDA context/driver/allocator overhead. Phase times are cumulative; SIMPLE excludes native setup. PCG work is not fixed.')

print('Per-cycle production timings (diagnostic reassembly excluded):')
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 for c in d.get('cycle_timings',[]):
  t=c['timing'];print(f"{d['mode']:12} {d['tets']:9d} cycle={c['step']} loop={c['seconds']:.4f}s static={t.get('static_flow_setup',0)+t.get('static_scalar_setup',0):.4f}s assembly={t.get('flow_assembly',0):.4f}s AMG={t.get('amg_host_setup',0):.4f}s symbolic={t.get('amg_symbolic',0):.4f}s numeric={t.get('amg_numeric_native',0):.4f}s SchurBC={t.get('schur_and_bc_setup',0):.4f}s SIMPLE={t.get('simple_iterations',0):.4f}s")

print("PMIS timing / retained GPU allocations:")
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 print(d['mode'],d['tets'],d.get('amg_backend'),d.get('amg_smoother'), 'levels',d['amg_levels'],'retained_MB',round(d.get('pmis_retained_bytes',0)/1e6,3),'operator/grid complexity',d.get('pmis_complexity'), 'pressure misses',d['pressure_misses'])
 for c in d.get('cycle_timings',[]):
  t=c['timing'];print(f"  cycle {c['step']} PMIS build+upload={t.get('pmis_initial_build',0):.6f}s fine refresh={t.get('pmis_fine_refresh',0):.6f}s PCG/SIMPLE={t.get('simple_iterations',0):.6f}s")

print("M6DE: allocation lifetime and momentum assembly breakdown (production cycles only)")
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 print(d['mode'],d['tets'], 'persistent',d.get('persistent_flow'), 'compact_segregated',d.get('compact_segregated'), 'fast_interior',d.get('fast_interior'), 'momentum_moments',d.get('fast_interior') in (2,3), 'peak_MB',round(d['peak_native_buffer_bytes']/1e6,3),'retained_flow_MB',round(d.get('retained_flow_bytes',0)/1e6,3))
 for c in d.get('cycle_timings',[]):
  t=c['timing'];print(f" cycle {c['step']} native_peak_MB={c.get('peak_native_buffer_bytes',0)/1e6:.3f} alloc={t.get('flow_native_alloc',0):.6f}s upload/zero={t.get('flow_native_upload_zero',0):.6f}s kernel={t.get('flow_native_kernel',0):.6f}s download={t.get('flow_native_download',0):.6f}s static_add/cross={t.get('static_flow_add',0):.6f}s k_tau_and_nut={sum(t.get(k,0) for k in ('scalar_assembly','scalar_solve','nut_projection')):.6f}s")
  print('  G5A bulk/wall split (seconds, cells):', {k:round(t.get(k,0),6) for k in ('g5_bulk_kernel','g5_wall_kernel','g5_bulk_cells','g5_wall_cells')})
 print(' initial nut projection before loop (s):',round(d.get('initial_nut_seconds',0),6))
 print(' peak by phase MB:',{k:round(v/1e6,3) for k,v in d.get('phase_peak_bytes',{}).items()})

print("M6G1 wall-distance setup:")
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 if 'wall_threads_actual' in d:
  print(d['mode'],d['tets'], 'threads',d['wall_threads_actual'],'layout',d['wall_distance_layout'],'tree_s',round(d['wall_tree_seconds'],6),'query_s',round(d['wall_query_seconds'],6),'distance_MB',round((d['wall_distance_value_bytes']+d['wall_distance_offset_bytes'])/1e6,3),'queries',d['wall_distance_queries'])

print("M6G2 host RSS snapshots (MB); HWM is cumulative process peak, not phase-local peak:")
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 print(d['mode'],d['tets'],'host_lean',d.get('host_lean',False))
 for group in ('host_setup_samples','host_phase_samples'):
  for key,v in d.get(group,{}).items():print(f"  {key:32s} RSS={v['rss_bytes']/1e6:9.3f} HWM={v['hwm_bytes']/1e6:9.3f}")

 for c in d.get('cycle_timings',[]):
  ss=c.get('host_samples',{});
  if ss: print('  cycle',c['step'],'end-of-phase RSS MB:',{k:round(v['rss_bytes']/1e6,2) for k,v in ss.items()})

print("M6G3 host Schur/BC subphase timings (overlap with SchurBC total):")
for d in sorted(data,key=lambda d:(d["mode"],d["tets"])):
 print(d["mode"],d["tets"],"host_threads_actual",d.get("host_threads_actual",0))
 for c in d.get("cycle_timings",[]):
  t=c["timing"];print("  cycle",c["step"],{k:round(t.get(k,0),6) for k in ("host_free_bc","host_nodal_blocks","host_schur_stage","host_color_pack","host_scalar_bc")})

print("G4A block-inverse timings (seconds), transfer bytes, and native backend:")
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 print(d['tets'],d.get('nodal_block_backend','host'),d['backend'])
 for c in d.get('cycle_timings',[]):
  t=c['timing'];print(' cycle',c['step'],{k:round(t.get(k,0),6) for k in ('host_nodal_blocks','g4a_alloc','g4a_upload','g4a_kernel','g4a_download','g4a_h2d_bytes','g4a_d2h_bytes','g4a_audit')})

print('G4B static addition, fused flow BC, and transitional scalar BC (subtimers overlap flow_assembly/host_scalar_bc):')
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 print(d['tets'],d.get('g4b_backend','host'),d['backend'])
 for c in d.get('cycle_timings',[]):
  t=c['timing'];print(' cycle',c['step'],{k:round(v,6) for k,v in t.items() if k.startswith('g4b_')})

print('G4C1 Schur/SIMPLE preparation (included in native setup, excludes other solver transfers):')
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 if d.get('g4c_schur'):
  print(d['tets'],d['backend'],'audit',d.get('audit_g4c'))
  for c in d['cycle_timings']:print(' cycle',c['step'],{k:round(v,6) for k,v in c['timing'].items() if k.startswith(('g4c_','g4c2_'))})

print('G4D1 scalar fused stages: explicit payloads exclude Krylov scalar reductions and static setup')
for d in sorted(data,key=lambda d:(d['mode'],d['tets'])):
 if d.get('g4d1'):
  print(d['tets'], 'scalar rtol',d['scalar_rtol'],'maxiter',d['scalar_maxiter'],'audit',d['audit_g4d1'])
  for c in d['cycle_timings']:print(' cycle',c['step'],{k:round(v,6) for k,v in c['timing'].items() if k.startswith('g4d1_')})
