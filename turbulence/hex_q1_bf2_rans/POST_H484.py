#!/usr/bin/env python3
import pathlib as P,sys,subprocess,csv
root=P.Path(__file__).resolve().parent
runs=[p for p in (root/'results_h447').glob('H484_ENAYET_*') if (p/'CASE_AT_LAUNCH.case').is_file()]
if len(sys.argv)>1:
 arg=sys.argv[1];selected=[p for p in runs if p.name.startswith('H484_ENAYET_Y50_'+arg.upper()+'_')]
 out=max(selected,key=lambda p:(p/'CASE_AT_LAUNCH.case').stat().st_mtime) if arg.upper() in ('OMEGA','TAU') and selected else P.Path(arg).resolve()
else:
 if not runs:raise SystemExit('No H484 run found')
 out=max(runs,key=lambda p:(p/'CASE_AT_LAUNCH.case').stat().st_mtime)
if not (out/'CASE_AT_LAUNCH.case').is_file():raise SystemExit(f'Invalid run: {out}')
print('H484 RUN:',out,flush=True)
subprocess.run([sys.executable,str(root/'LIVE_H484.py'),str(out),'--save'],check=True)
with (out/'physical_history.csv').open() as f: rows=list(csv.DictReader(f))
for r in rows:
 if int(r['iteration'])%25==0 or r is rows[-1]:print('it=%4s dp=%+.8g wallDrag=%.8g Cf=%.8g momentum=%.3e continuity=%.3e'%(r['iteration'],float(r['delta_p']),float(r['wall_drag_magnitude']),float(r['cf_area_mean']),float(r['momentum']),float(r['continuity'])))
if len(rows)>=25:
 for k in ['delta_p','wall_drag_magnitude']:
  vals=[float(r[k]) for r in rows[-25:]];print(f'Last 25 samples {k} relative range = {100*(max(vals)-min(vals))/max(abs(vals[-1]),1e-30):.6g}%')
print('Saved VTUs:',*[str(p) for p in sorted((out/'checkpoints').glob('it_*/FLOW_VERTEX.vtu'),key=lambda p:int(p.parent.name.split('_')[-1]))],sep='\n')
if (out/'solution.txt').exists():subprocess.run([sys.executable,str(root/'POST_H484_PROFILE.py'),str(out)],cwd=root,check=True)
else:print('Final field not written yet; live history and completed checkpoints remain available.')
