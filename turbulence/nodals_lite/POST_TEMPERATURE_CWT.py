import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--plot',action='store_true');a=p.parse_args();cfg=json.loads(Path(a.case).read_text());prefix=Path(cfg['output']);runs=sorted(x for x in prefix.parent.glob(prefix.name+'_*') if (x/'result.json').exists());r=runs[-1];d=json.loads((r/'result.json').read_text());s=np.loadtxt(r/'sections.csv',delimiter=',',skiprows=1);w=np.loadtxt(r/'direct_wall.csv',delimiter=',',skiprows=1);print('Run:',r);print(json.dumps(d,indent=2));print('\nx/D      Tb K       Tw K       Nu_reaction  Nu_direct*    Q/Qin');
for i in range(0,len(s),max(1,(len(s)-1)//10)):
    x,Q,Tb,Tw,Nu,q=s[i];nd=np.interp(x,w[:,0],w[:,1]) if w[0,0]<=x<=w[-1,0] else float('nan');print(f'{x:5.1f} {Tb:10.5f} {Tw:10.5f} {Nu:12.5f} {nd:11.5f} {Q/s[0,1]:11.7f}')
print('*Direct gradient flux interpolated from slab midpoints; inlet/outlet reaction values include corner/end effects.')
if a.plot:
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot(s[1:-1,0],s[1:-1,4],label='FE wall reaction');ax.plot(w[:,0],w[:,1],label='direct gradient');ax.axhline(d['Nu_exact'],ls='--',label='fully developed');ax.set(xlabel='x/D',ylabel='Nu');ax.legend();ax.set_ylim(0,15);fig.savefig(r/'nusselt.png',dpi=160)
    fig,ax=plt.subplots();ax.plot(s[:,0],s[:,2],label='bulk');ax.plot(s[:,0],s[:,3],label='wall');ax.set(xlabel='x/D',ylabel='Temperature (K)');ax.legend();fig.savefig(r/'temperature_axial.png',dpi=160)
    m=np.load(r/'temperature.npz');order=np.argsort(m['r']);fig,ax=plt.subplots();ax.plot(m['r'][order],m['profile_exact'][order],label='first Graetz mode');ax.scatter(m['r'],m['deficit_normalized'],s=8,label='P1');ax.set(xlabel='r (m)',ylabel='(Tw - T)/(Tw - Tb)');ax.legend();fig.savefig(r/'temperature_radial.png',dpi=160);plt.show()
