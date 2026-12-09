import os,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams
backend=sys.argv[1];rng=np.random.default_rng(920)
worst=0.
for stretch in (1.,.03,.001):
    x0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1]])@np.diag([1.,stretch,1.])
    X=np.concatenate([x0+[3*j,0,0] for j in range(16)])
    E=np.arange(64,dtype=np.int32).reshape(-1,4);mask=np.arange(16,dtype=np.int32);n=len(X)
    fields=(rng.normal(size=3*n),rng.uniform(.0001,.02,n),rng.uniform(.001,.03,n));dist=np.ones((len(E),27))
    vals={}
    for mode in ('stabilized','fp32','full32'):
        os.environ['NODALS_BF3_MOMENTS']=mode
        for b in dict.fromkeys(('cpu',backend)):
            model=Native(X,E,mask,ElementParams(1.508e-5,1,1,1,1),b,dist,True,fast_interior=2,compact_walls=True)
            M,r,w=model.flow(*fields)
            vals[mode,b]=[*(a.data.copy() for a in M),r.copy(),w.copy()]
            del model,M,r,w
        errs=[np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30) for a,b in zip(vals[mode,'cpu'],vals[mode,backend])]
        worst=max(worst,max(errs));print('NATIVE CPU/'+backend,mode,'stretch',stretch,'A B D G C rhs wall',errs,flush=True)
        assert max(errs)<(5e-5 if mode in ('fp32','full32') else 3e-11),errs
        errs=[np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30) for a,b in zip(vals['stabilized',backend],vals[mode,backend])]
        print('CHANGE FROM FP64 STABILIZED',mode,errs,flush=True)
        assert np.all(np.isfinite(errs)) and max(errs)<(5e-5 if mode in ('fp32','full32') else 3e-11),errs
print('PASS native CPU/backend parity max relative',worst)
