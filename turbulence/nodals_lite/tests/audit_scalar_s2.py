"""Compare dedicated FP64 projection with original native scalar mode 2.
Shared-node scatter, all wall masks, both BF3 settings, all quadrature modes,
three aspect ratios and changing fields on the same Native/cache instance.
"""
import os,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams
backend=sys.argv[1];rng=np.random.default_rng(13205);worst=worst_gpu=worst_den=0.;cases=0
os.environ['NODALS_BF3_MOMENTS']='full32_direct'
for stretch in (1.,.03,.001):
 x0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1]])@np.diag([1.,stretch,1.])
 # 16 disjoint tets and 16 identical copies sharing their nodes (arithmetic audit only).
 X=np.concatenate([x0+[3*j,0,0] for j in range(16)]);E=np.tile(np.arange(64,dtype=np.int32).reshape(-1,4),(2,1));mask=np.tile(np.arange(16,dtype=np.int32),2);n=len(X)
 vol=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1))/6
 exact_den=np.zeros(n);np.add.at(exact_den,E.ravel(),np.repeat(vol/4,4))
 for bf in (0,1):
  for optimized in (False,True,'full','stabilization_high'):
   dist=rng.uniform(.002,1,(len(E),27));offsets=None
   if optimized is True or optimized=='stabilization_high':
    lengths=np.where((mask!=0)&bool(bf),27,4);offsets=np.r_[0,np.cumsum(lengths)].astype(np.int32);dist=np.concatenate([d[:l] for d,l in zip(dist,lengths)])
   models={(b,a):Native(X,E,mask,ElementParams(1.508e-5,1,1,1,bf),b,dist,optimized,fast_interior=2,compact_walls=True,dist_offsets=offsets,nut_projection=a) for b in dict.fromkeys(('cpu',backend)) for a in ('baseline','dedicated')}
   for state in range(3):
    u=rng.normal(size=3*n)*(0. if state==0 else (1. if state==1 else 40.));k=rng.uniform(.0001,.2,n);tau=rng.uniform(.0001,.3,n)
    if state==2:tau[::3]=1e-10;k[::7]=0.
    vals={key:model.scalar(u,k,tau,2) for key,model in models.items()}
    for b in dict.fromkeys(('cpu',backend)):
     a=vals[b,'baseline'];v=vals[b,'dedicated'];rel=np.linalg.norm(a-v)/max(np.linalg.norm(a),1e-30);worst=max(worst,rel);assert rel<3e-10,rel
     model=models[b,'dedicated'];derr=np.linalg.norm(model.nut_den-exact_den)/np.linalg.norm(exact_den);worst_den=max(worst_den,derr);assert derr<3e-12,derr
     assert model.stats['nut_den_builds']==1 and model.stats['nut_den_cache_hits']==state
    for a in ('baseline','dedicated'):
     v=vals['cpu',a];w=vals[backend,a];rel=np.linalg.norm(v-w)/max(np.linalg.norm(v),1e-30);worst_gpu=max(worst_gpu,rel);assert rel<3e-10,rel
    cases+=1
print('PASS',cases,'multi-element states,',32*cases,'element states; max relative projection difference',worst,'cached denominator',worst_den,'CPU/backend',worst_gpu,flush=True)
