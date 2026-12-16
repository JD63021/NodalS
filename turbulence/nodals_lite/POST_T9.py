#!/usr/bin/env python3
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('case',nargs='?',default='cases/thermal_T9_double_pipe.case');p.add_argument('--plot',action='store_true');p.add_argument('--run');a=p.parse_args();c=json.loads(Path(a.case).read_text());q=Path(c['output']);runs=sorted(x for x in q.parent.glob(q.name+'_*') if (x/'result.json').exists());r=Path(a.run) if a.run else (runs[-1] if runs else None)
if r is None:raise SystemExit('No finished T9 run; inspect hot_flow.log and cold_flow.log in latest run directory')
d=json.loads((r/'result.json').read_text());print('Run:',r);print(json.dumps({k:v for k,v in d.items() if k not in ('history','profiles')},indent=2));print('update   Tits    inner rel    global rel  native s')
for h in d['history']:print(f"{h['update']:5d} {h['its']:6d} {h['inner_rel']:12.3e} {h['global_rel']:12.3e} {h['native_s']:10.5f}")
print('T9 PASS' if d['pass'] else 'T9 REVIEW')
if a.plot:
 import matplotlib.pyplot as plt
 for name,prof in d['profiles'].items():
  z=prof['s_m'];z=[c['length_m']-x for x in z] if name=='cold' and d['arrangement']=='counterflow' else z;plt.plot(z,prof['Tb_K'],label=name)
 plt.xlabel('Physical axial coordinate (m)');plt.ylabel('Bulk temperature (K)');plt.legend();plt.grid();plt.show()
