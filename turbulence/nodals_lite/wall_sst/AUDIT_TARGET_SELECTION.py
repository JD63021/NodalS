import ctypes as ct
import numpy as np
from pathlib import Path
from run_wall_sst import resolve
P=ct.c_void_p;ptr=lambda a:P(a.ctypes.data)
lib=ct.CDLL(str(Path(__file__).resolve().parent/'build/liba7_adaptive_sampler.so'))
f=lib.a7_adaptive_sample
f.argtypes=[ct.c_int]+[P]*11+[ct.c_double,P]+[ct.c_double]*4+[ct.c_int,P,P,ct.c_int,P,P,P];f.restype=ct.c_int
X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
E=np.array([[0,1,2,3]],np.int32);g=np.array([[[-1.,-1.,-1.],[1,0,0],[0,1,0],[0,0,1]]]);n=-g/np.linalg.norm(g,axis=2,keepdims=True)
adj=np.full(4,-1,np.int32);mask=np.array([8],np.int32);we=np.array([0],np.int32);wo=np.array([3],np.int32);phys=np.array([1],np.int32)
U=np.tile([10.,0,0],(4,1));k=np.full(4,.1);lag=np.ones(1)
for model in ('ktau_sst','komega_sst'):
    for wall in ('centroid','adaptive'):
        cfg=resolve(dict(turbulence_model=model,wall_sampling=wall,inlet_tau=.1,adaptive_tau_yplus=50.))
        assert cfg['adaptive_tau_yplus']==50. and cfg['wall_sampling']==wall
        assert resolve(dict(cfg,adaptive_tau_yplus=300.))['adaptive_tau_yplus']==300.
results=[]
for target in (50.,300.):
    states=np.zeros((1,8));diag=np.zeros((1,9));ref=np.zeros(1);ce=np.full((1,30),-2,np.int32);cb=np.zeros((1,30,4))
    code=f(1,*[ptr(a) for a in (X,E,g,n,adj,mask,we,wo,phys,U,k)],1e-5,ptr(lag),30.,300.,target,.1,1,ptr(states),ptr(diag),1,ptr(ref),ptr(ce),ptr(cb))
    assert code==0 and diag[0,0]==1 and diag[0,1]==1
    assert np.isclose(diag[0,4],target*1e-5)
    results.append(states[0].copy());print('TARGET',target,'distance',diag[0,4],'omega_wall',states[0,7])
assert np.allclose(results[0][:7],results[1][:7]) and results[0][7]!=results[1][7]
print('TARGET PASS: turbulence sampling changes independently of momentum state')
