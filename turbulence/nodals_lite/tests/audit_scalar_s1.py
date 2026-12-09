import os,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams
backend=sys.argv[1];rng=np.random.default_rng(13204);worst=0.;worst_gpu=0.;cases=0
# All 16 wall masks (including no wall), anisotropic and rotated geometries;
# both packed and dense distance layouts, optimized/full/high-stabilization quadrature,
# BF3 off/on, three field states. Compare assembled matrices and RHS (and unchanged projection).
for stretch in (1.,.03,.001):
    x0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1]])@np.diag([1.,stretch,1.])
    X=np.concatenate([x0+[3*j,0,0] for j in range(16)])
    E=np.arange(64,dtype=np.int32).reshape(-1,4);mask=np.arange(16,dtype=np.int32);n=len(X)
    for bf in (0,1):
      for optimized in (True,'full','stabilization_high'):
        dist=rng.uniform(.002,1,(len(E),27));offsets=None
        if optimized is True or optimized=='stabilization_high':
          lengths=np.where((mask!=0)&bool(bf),27,4);offsets=np.r_[0,np.cumsum(lengths)].astype(np.int32);dist=np.concatenate([d[:l] for d,l in zip(dist,lengths)])
        for state in range(3):
          u=rng.normal(size=3*n)*(0. if state==0 else (1. if state==1 else 40.))
          k=rng.uniform(.0001,.2,n);tau=rng.uniform(.0001,.3,n)
          if state==2:tau[::3]=1e-10;k[::7]=0.
          vals={}
          for arm in ('full32','full32_direct'):
            os.environ['NODALS_BF3_MOMENTS']=arm
            for b in dict.fromkeys(('cpu',backend)):
              model=Native(X,E,mask,ElementParams(1.508e-5,1,1,1,bf),b,dist,optimized,fast_interior=2,compact_walls=True,dist_offsets=offsets)
              values=[]
              for mode in (0,1):
                A,f=model.scalar(u,k,tau,mode);values.extend((A.data.copy(),f.copy()))
              values.append(model.scalar(u,k,tau,2).copy());vals[arm,b]=values
          def compare(a,b):return [float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)) for x,y in zip(a,b)]
          for b in dict.fromkeys(('cpu',backend)):
            err=compare(vals['full32',b],vals['full32_direct',b]);worst=max(worst,max(err));assert max(err)<3e-10,err
          for arm in ('full32','full32_direct'):
            err=compare(vals[arm,'cpu'],vals[arm,backend]);worst_gpu=max(worst_gpu,max(err));assert max(err)<3e-10,err
          cases+=1
print('PASS',cases,'multi-element states,',16*cases,'element states; max relative matrix/RHS/projection difference',worst,'CPU/backend',worst_gpu,flush=True)
