import sys,pathlib,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams,ROOT
from wall_distance import evaluate
from mesh_input import boundary
m=np.load(ROOT/'meshes/rotated.npz');X=m['X'];E=m['E'].astype(np.int32);neg=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1))<0;E[neg,1:3]=E[neg,1:3][:,::-1];wf=m['wall_faces'];faces,owner,opp=boundary(E)
wallset={tuple(sorted(f)) for f in wf};selected=np.array([tuple(f) in wallset for f in faces]);mask=np.zeros(len(E),np.int32);np.bitwise_or.at(mask,owner[selected],1<<opp[selected]);assert np.any(mask==0) and np.any(mask!=0)
backend='gpu' if ct.CDLL(str(ROOT/'build/librans.so')).rans_is_cuda() else 'cpu'
rng=np.random.default_rng(61);u=np.ascontiguousarray(m['initial_velocity'].T).ravel();k=rng.uniform(.001,.003,len(X));tau=rng.uniform(.05,.1,len(X));worst=0.
for bf,optimized in [(1,True),(0,True),(1,'full'),(1,'stabilization_high'),(1,False)]:
    light=bool(optimized) and optimized!='full';mk=mask if bf else np.zeros_like(mask)
    dense,_,_=evaluate(X,E,wf,mk,light,1,False,True)
    ref=np.concatenate([dense[e,:4 if light and not mk[e] else 27] for e in range(len(E))])
    for threads in (1,4,8):
        d,o,info=evaluate(X,E,wf,mk,light,threads,True)
        val=d if o is not None else d.ravel();assert np.array_equal(val,ref),(bf,optimized,threads)
    p=ElementParams(2e-5,1.,1.,1.,bf)
    a=Native(X,E,mask,p,backend,dense,optimized);b=Native(X,E,mask,p,backend,d,optimized,dist_offsets=o)
    for mode in (0,1,2):
        aa=a.scalar(u,k,tau,mode);bb=b.scalar(u,k,tau,mode)
        for av,bv in ([(aa,bb)] if mode==2 else [(aa[0].data,bb[0].data),(aa[1],bb[1])]):
            rel=np.linalg.norm(av-bv)/max(np.linalg.norm(av),1e-30);worst=max(worst,rel);assert rel<1e-10,(mode,rel)
    print('M6G1 BF3',bf,'quadrature',optimized,'distance parity exact','bytes dense',dense.nbytes,'bytes new',d.nbytes+(o.nbytes if o is not None else 0))
print('PASS M6G1 scalar k/tau/nut parity, max relative error',worst)
