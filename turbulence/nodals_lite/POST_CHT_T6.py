#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--plot',action='store_true');a=p.parse_args();c=json.loads(Path(a.case).read_text());prefix=Path(c['output']);runs=[r for r in prefix.parent.glob(prefix.name+'_*') if (r/'result.json').is_file()]
if not runs:raise SystemExit('No T6 results')
r=max(runs,key=lambda x:x.name);d=json.loads((r/'result.json').read_text());print('Run:',r)
print('Test                  fluid tets solid tets       Nu      Nu err%    global err%  interface err%   status')
for x in d['tests']:
 print(f"{x['test']:22s} {x['fluid_tets']:9d} {x['solid_tets']:10d} {x['Nu_reaction_30_40D']:9.5f} {x['Nu_error_pct']:+10.4f} {x['global_energy_error_pct']:+13.3e} {x['interface_balance_pct']:+14.3e} {'PASS' if x['pass'] else 'FAIL'}")
for x in d['tests']:
 print('\n'+x['test']);print(json.dumps(x,indent=2));s=np.genfromtxt(r/x['test']/'sections.csv',delimiter=',',names=True);print('x/D      Tb K       Ti K       q reaction W/m2     Nu reaction')
 for v in s[::max(1,(len(s)-1)//10)]:print(f"{v['x_D']:5.1f} {v['Tb_K']:10.5f} {v['Ti_K']:10.5f} {v['q_interface_reaction_W_m2']:17.5f} {v['Nu_reaction']:13.5f}")
print('T6',('PASS' if d['all_pass'] else 'FAIL') if d.get('complete') else 'INCOMPLETE')
if a.plot:
 import matplotlib.pyplot as plt
 for x in d['tests']:
  s=np.genfromtxt(r/x['test']/'sections.csv',delimiter=',',names=True);plt.figure();plt.plot(s['x_D'],s['Tb_K'],label='Bulk fluid');plt.plot(s['x_D'],s['Ti_K'],label='Interface');plt.xlabel('x/D');plt.ylabel('Temperature (K)');plt.title(x['test']);plt.legend();plt.grid();plt.tight_layout();plt.figure();plt.plot(s['x_D'],s['Nu_reaction'],label='Interface reaction');plt.axhline(x['Nu_reference'],linestyle='--',label='Fully developed CHF reference');plt.xlabel('x/D');plt.ylabel('Nu');plt.title(x['test']);plt.legend();plt.grid();plt.tight_layout()
 plt.show()
