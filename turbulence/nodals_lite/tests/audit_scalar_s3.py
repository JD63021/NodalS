import os,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams
backend=sys.argv[1];os.environ['NODALS_BF3_MOMENTS']='full32_wall_split';rng=np.random.default_rng(20261209);worst=0.;cross=0.;cases=0
for stretch in (1.,.03,.001):
 x0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1]])@np.diag([1.,stretch,1.]);X=np.concatenate([x0+[3*j,0,0] for j in range(16)]);E=np.arange(64,dtype=np.int32).reshape(-1,4);mask=np.arange(16,dtype=np.int32);n=len(X)
 for masks in (mask,np.zeros_like(mask),np.ones_like(mask)):
  for packed in (False,True):
   dist=rng.uniform(.002,1,(len(E),27));offsets=None
   if packed:
    lengths=np.where(masks!=0,27,4);offsets=np.r_[0,np.cumsum(lengths)].astype(np.int32);dist=np.concatenate([d[:l] for d,l in zip(dist,lengths)])
   for state in range(3):
    u=rng.normal(size=3*n)*(0. if state==0 else (1 if state==1 else 40.));k=rng.uniform(.0001,.2,n);tau=rng.uniform(.0001,.3,n)
    if state==2:tau[::3]=1e-10;k[::7]=0.
    vals={}
    for b in dict.fromkeys(('cpu',backend)):
     for arm in ('mixed','split'):
      model=Native(X,E,masks,ElementParams(1.508e-5,1,1,1,1),b,dist,True,fast_interior=2,compact_walls=True,dist_offsets=offsets,nut_projection='dedicated',scalar_execution=arm)
      a=[]
      for mode in (0,1):
       A,f=model.scalar(u,k,tau,mode);a.extend((A.data.copy(),f.copy()))
      a.append(model.scalar(u,k,tau,2).copy());vals[b,arm]=a
     err=max(float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)) for x,y in zip(vals[b,'mixed'],vals[b,'split']));worst=max(worst,err);assert err<3e-10,err
    for arm in ('mixed','split'):
     err=max(float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)) for x,y in zip(vals['cpu',arm],vals[backend,arm]));cross=max(cross,err);assert err<3e-10,err
    cases+=1
print('PASS',cases,'multi-element states,',16*cases,'element states; max mixed/split matrix/RHS/projection relative difference',worst,'CPU/backend',cross,flush=True)
