import json,sys
from pathlib import Path
import numpy as np
r=Path(sys.argv[1]);c=json.loads((r/'case.json').read_text());h=json.loads((r/'history.json').read_text());omega=c.get('turbulence_model')=='komega_sst';name='omega' if omega else 'tau';print('A9',r,'model',c.get('turbulence_model'),'scalar_rtol',c['scalar_rtol'])
print(f'it kIts {name}Its kRtol {name}Rtol negativeK negative{name} limited prod_s')
for x in h:
    if x['it']==1 or x['it']%20==0 or x is h[-1]:print(x['it'],x['k_iterations'],x['tau_iterations'],f"{x['k_true_rtol']:.3e}",f"{x['tau_true_rtol']:.3e}",x['negative_k'],x['negative_tau'],x['tau_limited'],f"{x['production_seconds']:.4f}")
q=h[-50:];print('Last 50 mean k/',name,'iterations',np.mean([x['k_iterations'] for x in q]),np.mean([x['tau_iterations'] for x in q]));print('Scalar misses',sum(x.get('scalar_misses',0) for x in q));print('Geometry sample seconds',np.mean([x.get('timing',{}).get('adaptive_wall_sampling',0) for x in q]))
with np.load(r/'checkpoint.npz') as z:
    if omega:
        assert str(z['turbulence_model'])=='komega_sst' and np.allclose(z['tau']*z['omega'],1,rtol=1e-12)
        print('Direct omega checkpoint',int(z['it']),'omega min/max',z['omega'].min(),z['omega'].max())
