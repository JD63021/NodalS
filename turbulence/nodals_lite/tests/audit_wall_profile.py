"""Check all matrices, RHS and stored wall states in fused and split paths."""
import os,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams
backend=sys.argv[1];rng=np.random.default_rng(20261209);worst=np.zeros(7);states=0
for stretch in (1.,.03,.001):
    x0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1]])@np.diag([1.,stretch,1.])
    X=np.concatenate([x0+[3*j,0,0] for j in range(16)])
    # repeated connectivity intentionally exercises shared-node scatter; no physical mesh claim
    E=np.tile(np.arange(64,dtype=np.int32).reshape(-1,4),(2,1));mask=np.tile(np.arange(16,dtype=np.int32),2);n=len(X)
    models={}
    for variant in ('full32_direct','full32_wall_split'):
        os.environ['NODALS_BF3_MOMENTS']=variant
        models[variant]=Native(X,E,mask,ElementParams(1.508e-5,1,1,1,1),backend,np.ones((len(E),27)),True,fast_interior=2,compact_walls=True,nut_projection='dedicated')
    for speed in (0.,.001,1.,50.):
        fields=(speed*rng.normal(size=3*n),rng.uniform(.0001,.02,n),rng.uniform(.001,.03,n));vals={}
        for variant,m in models.items():
            M,r,w=m.flow(*fields);vals[variant]=[*(a.data.copy() for a in M),r.copy(),w.copy()]
        err=np.array([np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30) for a,b in zip(*vals.values())]);worst=np.maximum(worst,err)
        # FP32 volume integration stays identical; compiler scheduling may change its rounding on CUDA.
        assert np.all(np.isfinite(err)) and max(err[:6])<3e-6 and err[6]<3e-12,err
        states+=1
print('PASS',backend,states,'states',32*states,'element evaluations per arm; max relative A B D G C RHS wall-state',worst.tolist())
