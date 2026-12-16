#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--plot',action='store_true');a=p.parse_args();cfg=json.loads(Path(a.case).read_text());prefix=Path(cfg['output']);runs=sorted(x for x in prefix.parent.glob(prefix.name+'_*') if (x/'result.json').exists())
if not runs:raise SystemExit('No completed T4 run for '+str(prefix))
r=runs[-1];d=json.loads((r/'result.json').read_text());s=np.loadtxt(r/'sections.csv',delimiter=',',skiprows=1);print('Run:',r);print(json.dumps(d,indent=2));print('\nx/D       Tb K       Tw physical K   Tc K        q W/m2     Nu      Q/Qin')
for i in sorted(set(list(range(0,len(s),max(1,len(s)//10)))+[len(s)-1])):
    x,Q,Tb,Tw,Tc,q,Nu,raw=s[i];print(f'{x:6.2f} {Tb:11.5f} {Tw:11.5f} {Tc:11.5f} {q:11.4f} {Nu:10.3f} {Q/d["Q_in"]:11.7f}')
if a.plot:
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot(s[:,0],s[:,6],label='CWT wall resistance');
    if d['Nu_DNS_CWT'] is not None:ax.axhline(d['Nu_DNS_CWT'],ls='--',label='CWT DNS')
    ax.set(xlabel='x/D',ylabel='Nu');ax.legend();fig.tight_layout();fig.savefig(r/'nusselt.png',dpi=160)
    fig,ax=plt.subplots();ax.plot(s[:,0],s[:,2],label='Bulk');ax.plot(s[:,0],s[:,3],label='Physical wall');ax.plot(s[:,0],s[:,4],label='Sample centroid');ax.plot(s[:,0],s[:,7],label='Numerical wall trace');ax.set(xlabel='x/D',ylabel='Temperature (K)');ax.legend();fig.tight_layout();fig.savefig(r/'temperature.png',dpi=160)
    fig,ax=plt.subplots();ax.plot(s[:,0],s[:,5]);ax.set(xlabel='x/D',ylabel='Heat flux into fluid (W/m²)');fig.tight_layout();fig.savefig(r/'wall_heat_flux.png',dpi=160);plt.show()
