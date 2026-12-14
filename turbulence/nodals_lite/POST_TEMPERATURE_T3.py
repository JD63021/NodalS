import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--plot',action='store_true');a=p.parse_args();cfg=json.loads(Path(a.case).read_text());prefix=Path(cfg['output']);runs=sorted(x for x in prefix.parent.glob(prefix.name+'_*') if (x/'result.json').exists());r=runs[-1];d=json.loads((r/'result.json').read_text());s=np.loadtxt(r/'sections.csv',delimiter=',',skiprows=1);print('Run:',r);print(json.dumps(d,indent=2));print('\nx/D      Tb K       Tw model K  Nu model   Nu raw      Q/Qin');
for i in sorted(set(list(range(0,len(s),max(1,len(s)//10)))+[len(s)-1])):
    x,Q,Tb,Tw,Nu,raw=s[i];print(f'{x:6.2f} {Tb:10.5f} {Tw:10.5f} {Nu:10.3f} {raw:10.3f} {Q/d["Q_in"]:11.7f}')
if a.plot:
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot(s[:,0],s[:,4],label='Jayatilleke centroid');ax.plot(s[:,0],s[:,5],label='raw wall P1');
    if d['Nu_DNS'] is not None:ax.axhline(d['Nu_DNS'],ls='--',label='CHF DNS')
    ax.set(xlabel='x/D',ylabel='Nu');ax.legend();fig.savefig(r/'nusselt.png',dpi=160)
    z=np.load(r/'temperature.npz');fig,ax=plt.subplots();mask=z['yplus_profile']>1e-6;ax.semilogx(z['yplus_profile'][mask],z['Tplus_profile'][mask],'.');ax.set(xlabel='y+',ylabel='T+ (model wall reference)');fig.savefig(r/'temperature_wall_units.png',dpi=160);plt.show()
