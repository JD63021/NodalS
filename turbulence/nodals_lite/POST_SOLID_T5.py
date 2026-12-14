#!/usr/bin/env python3
"""Report latest completed T5 suite and optionally plot fine-mesh profiles."""
import argparse,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('case',nargs='?',default='cases/thermal_T5_solid.case');p.add_argument('--plot',action='store_true');a=p.parse_args();cfg=json.loads(Path(a.case).read_text());prefix=Path(cfg['output']);runs=[]
    for d in prefix.parent.glob(prefix.name+'_*'):
        if (d/'result.json').is_file():
            r=json.loads((d/'result.json').read_text())
            if r.get('complete'):runs.append(d)
    if not runs:raise SystemExit('No completed T5 result for '+str(prefix))
    out=max(runs,key=lambda d:(d/'result.json').stat().st_mtime_ns);r=json.loads((out/'result.json').read_text());print('Run:',out)
    print(f"{'Test':27} {'level':>5} {'tets':>8} {'Tmax K':>12} {'exact K':>12} {'L2 K':>11} {'order':>7} {'reaction %':>12} {'direct %':>10}  status")
    for d in r['tests']:
        print(f"{d['test']:27} {d['level']:5d} {d['tets']:8d} {d['T_max_K']:12.6f} {d['T_exact_max_at_nodes_K']:12.6f} {d['L2_RMS_K']:11.4g} {d.get('observed_L2_order',float('nan')):7.3f} {d['reaction_energy_error_pct']:12.3e} {d['direct_energy_error_pct']:10.4f}  {'PASS' if d['pass'] else 'FAIL'}")
    for d in r['tests']:
        if d['level']!=max(x['level'] for x in r['tests'] if x['test']==d['test']):continue
        print('\nFine mesh:',d['test']);print(json.dumps(d,indent=2))
    print('\nT5', 'PASS' if r['all_pass'] else 'FAIL')
    if a.plot:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        for ax,c in zip(axes.ravel(),cfg['benchmarks']):
            lev=max(x['level'] for x in r['tests'] if x['test']==c['name']);f=out/(c['name']+'_L'+str(lev))/'checkpoint.npz'
            if not f.exists():ax.set_title('No saved fields');continue
            with np.load(f) as z:
                X=z['X'];x=X[:,0] if c['geometry']=='slab' else np.linalg.norm(X[:,:2],axis=1);order=np.argsort(x);ax.plot(x[order]*1000,z['T_exact'][order],label='Analytical');ax.scatter(x*1000,z['T'],s=3,alpha=.2,label='P1 nodes')
            ax.set(title=c['name'],xlabel='x (mm)' if c['geometry']=='slab' else 'radius (mm)',ylabel='Temperature (K)');ax.legend()
        fig.savefig(out/'profiles.png',dpi=160);plt.show()
if __name__=='__main__':main()
