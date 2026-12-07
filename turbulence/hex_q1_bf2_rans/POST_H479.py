#!/usr/bin/env python3
import pathlib as P,sys,subprocess,json,statistics,collections
root=P.Path(__file__).resolve().parent
runs=[p for p in (root/'results_h447').glob('H479_*') if (p/'CASE_AT_LAUNCH.case').exists()]
out=P.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else max(runs,key=lambda p:(p/'CASE_AT_LAUNCH.case').stat().st_mtime).resolve()
subprocess.run([sys.executable,str(root/'POST_H470C.py'),str(out)],check=True)
if (out/'nut_qp_mixed.txt').exists():
 import configparser
 c=configparser.ConfigParser();c.read(out/'CASE_AT_LAUNCH.case')
 if P.Path(c['pcd']['mesh']).name.startswith('h447_50D_'):
  subprocess.run([sys.executable,str(root/'AUDIT_H473_MIXED_FORCE.py'),str(out)],check=True,cwd=root)
lines=(out/'run.log').read_text().splitlines()
for l in lines:
 if l.startswith(('H473_QUADRATURE','H473C_CACHE ','H474_SCATTER ')):print(l)
handoff=[dict(x.split('=',1) for x in l.split()[1:] if '=' in x) for l in lines if l.startswith('H475_HANDOFF ')]
if handoff:
 print('H475 HANDOFF first:',handoff[0]);print('H475 HANDOFF last:',handoff[-1]);print('H475 F value bytes potentially avoided (audit-free):',sum(int(x['F_bytes_avoided']) for x in handoff))
mom=[dict(x.split('=',1) for x in l.split()[1:] if '=' in x) for l in lines if l.startswith('H476_HANDOFF ')]
if mom:
 print('H476 momentum handoff first:',mom[0]);print('H476 momentum handoff last:',mom[-1]);print('H476 total H2D bytes avoided:',sum(int(x['H2D_bytes_avoided']) for x in mom))
refresh=[dict(x.split('=',1) for x in l.split()[1:] if '=' in x) for l in lines if l.startswith('H474_PCD ')]
if refresh:
 print('H474 PERSISTENCE first:',refresh[0]);print('H474 PERSISTENCE last:',refresh[-1]);print('H474 allocations after first refresh:',sum(int(x['refresh_allocations']) for x in refresh[1:]))
red=[dict(x.split('=',1) for x in l.split()[1:] if '=' in x) for l in lines if l.startswith('H478_REDUCTIONS ')]
flow=[dict(x.split('=',1) for x in l.split()[1:] if '=' in x) for l in lines if l.startswith('H477_FLOW_START ')]
if red:print('H478 orthogonalization reductions:',{k:sum(int(x[k]) for x in red) for k in ('orthogonalization_batches','orthogonalization_dots','orthogonalization_host_syncs')})
if flow:print('H477 initial-vector H2D bytes avoided:',sum(int(x['H2D_bytes_avoided']) for x in flow))
rows=collections.defaultdict(list); audits=collections.defaultdict(list); errs=collections.defaultdict(list)
for log in out.glob('run.log'):
 for l in log.read_text().splitlines():
  if not l.startswith(('H471B_STAGE ','H471A_STAGE ','H471A_TIMING ','H470_VOLUME ','H470C_AUX ','H473C_CACHE ','H474_SCATTER ','H477_STAGE ')):continue
  d=dict(x.split('=',1) for x in l.split()[1:] if '=' in x)
  stage=d.get('stage', 'gpu_volume' if l.startswith('H470_VOLUME') else 'gpu_auxiliary')
  rows[stage].append(float(d['seconds']))
  if d.get('audit')=='on':
   if 'audit_seconds' in d:audits[stage].append(float(d['audit_seconds']))
   errs[stage].append(max(float(v) for k,v in d.items() if k.endswith('_rel')))
prec=[dict(x.split('=',1) for x in l.split()[1:] if '=' in x) for l in lines if l.startswith('H479_PRECISION ')]
fprefresh=[dict(x.split('=',1) for x in l.split()[1:] if '=' in x) for l in lines if l.startswith('H479_REFRESH ')]
if prec:
 print('H479 precision first:',prec[0]);print('H479 precision last:',prec[-1]);print('H479 FP32 work:',{k:sum(int(x[k]) for x in prec) for k in ('fp32_momentum_pairs','fp32_aux_cycles','fp32_schur_cycles')})
for l in lines:
 if l.startswith('H479_FALLBACK '):print(l)
for x in fprefresh:rows['fp32_mirror_refresh'].append(float(x['seconds']))
for x in refresh:
 rows['pcd_matrix_value_refresh'].append(float(x['matrix_seconds']))
 rows['schur_hierarchy_build' if x['rebuilt']=='1' else 'schur_numeric_refresh'].append(float(x['schur_seconds']))
h=json.loads((out/'history.json').read_text()) if (out/'history.json').exists() else []
for k,stage in [('seconds','pcd_inprocess_solve_total'),('native_refresh_seconds','pcd_native_setup'),('native_solve_seconds','pcd_native_solve')]:
 rows[stage]=[float(r[k]) for r in h if k in r]
sumry=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else {}
print('\nH479 TIMING SUMMARY (synchronized backend wall times; inclusive rows overlap, do not sum)')
print(f"{'stage':34s} {'calls':>6s} {'total s':>11s} {'mean s':>10s} {'median s':>10s} {'audit s':>10s} {'max audit rel':>14s}")
report={}
for stage,a in rows.items():
 if not a:continue
 r=dict(calls=len(a),total_seconds=sum(a),mean_seconds=statistics.mean(a),median_seconds=statistics.median(a),audit_seconds=sum(audits[stage]),max_audit_rel=max(errs[stage],default=None));report[stage]=r
 e=r['max_audit_rel'];es='-' if e is None else format(e,'.3e');print(f"{stage:34s} {len(a):6d} {sum(a):11.5f} {r['mean_seconds']:10.5f} {r['median_seconds']:10.5f} {r['audit_seconds']:10.5f} {es:>14s}")
if sumry.get('outer_updates'):print('Total wall seconds:',sumry['wall_clock_seconds'],'seconds/outer:',sumry['wall_clock_seconds']/sumry['outer_updates'])
print('GPU stage times include data transfer. H470 volume/aux CPU audit overhead is not separately timed. Momentum assembly and PCD export totals include constituent work; In-process PCD includes native setup and solve; export is host-memory staging.')
(out/'timings_h479.json').write_text(json.dumps({'stages':report,'summary':sumry,'persistence':refresh,'handoff':handoff,'momentum_handoff':mom,'reductions':red,'flow_reuse':flow,'precision':prec,'fp32_refresh':fprefresh},indent=2))
