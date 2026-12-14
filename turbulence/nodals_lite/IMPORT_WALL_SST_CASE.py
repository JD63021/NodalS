#!/usr/bin/env python3
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--outer',type=int);p.add_argument('--model',choices=['ktau_sst','komega_sst']);p.add_argument('--wall',choices=['centroid','adaptive']);p.add_argument('--target',type=float);a=p.parse_args()
c=json.loads(a.source.read_text());base=a.source.resolve().parent.parent
for k in ('mesh','potential_initial_file'):
    if c.get(k):
        f=Path(c[k]).expanduser();c[k]=str((f if f.is_absolute() else base/f).resolve())
        if not Path(c[k]).is_file():raise FileNotFoundError(c[k])
c['output']='results/'+a.destination.stem
c['restart_checkpoint']=None
if a.outer is not None:c['outer_maxiter']=a.outer
if a.model is not None:c['turbulence_model']=a.model
if a.wall is not None:c['wall_sampling']=a.wall
if a.target is not None:c['adaptive_tau_yplus']=a.target
c.setdefault('wall_sampling','adaptive');c.setdefault('turbulence_model','ktau_sst')
a.destination.parent.mkdir(parents=True,exist_ok=True)
with a.destination.open('x') as f:f.write(json.dumps(c,indent=2)+'\n')
print('Created',a.destination,'mesh',c['mesh'],'model',c['turbulence_model'],'wall',c['wall_sampling'],'target',c.get('adaptive_tau_yplus'))
