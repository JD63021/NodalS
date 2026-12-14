#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('case',nargs='?',default='cases/thermal_T8_cht.case');p.add_argument('--plot',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args();c=json.loads(Path(a.case).read_text());prefix=Path(c['output']);runs=sorted(x for x in prefix.parent.glob(prefix.name+'_*') if (x/'result.json').exists());r=a.run or (runs[-1] if runs else None)
if r is None:raise SystemExit('No completed T8 run')
d=json.loads((r/'result.json').read_text());print('Run:',r);print(json.dumps(d,indent=2));s=np.genfromtxt(r/'sections.csv',delimiter=',',names=True);print('\nx/D     Tb K      Ts wall K    Tc K      q W/m2     Nu      Q/Qin')
for i in sorted(set(list(range(0,len(s),max(1,len(s)//10)))+[len(s)-1])):
    v=s[i];print(f"{v['x_D']:5.2f} {v['Tb_K']:10.5f} {v['Ts_wall_K']:10.5f} {v['Tc_K']:10.5f} {v['q_W_m2']:10.4f} {v['Nu']:9.3f} {v['Q']/s[0]['Q']:10.7f}")
print('T8','PASS' if d['pass'] else 'FAIL','; CHF reference comparison:',d['Nu_within_comparison_target'])
if a.plot:
    import matplotlib.pyplot as plt
    for keys,ylab,name in [(['Tb_K','Ts_wall_K','Tc_K'],'Temperature (K)','temperature'),(['q_W_m2'],'Heat flux (W/m²)','flux'),(['Nu'],'Nusselt number','Nu')]:
        plt.figure();[plt.plot(s['x_D'],s[k],label=k) for k in keys];plt.xlabel('x/D');plt.ylabel(ylab);plt.legend();plt.tight_layout();plt.savefig(r/(name+'.png'),dpi=150)
    plt.show()
