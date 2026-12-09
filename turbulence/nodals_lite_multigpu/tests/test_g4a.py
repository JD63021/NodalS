import sys,pathlib,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams,ROOT
from nodal_blocks import native_inverse,audit_inverse
sol=ct.CDLL(str(ROOT/'build/libsimple.so'));backend='gpu' if sol.simple_is_cuda() else 'cpu'
rng=np.random.default_rng(419)
J=rng.normal(size=(10003,3,3));skew=rng.normal(size=J.shape);H=J@J.transpose(0,2,1)+.1*np.eye(3)+.2*(skew-skew.transpose(0,2,1))
H*=10.**rng.uniform(-100,100,size=(len(H),1,1))
extra=np.array([[[1,8,0],[-8,1,0],[0,0,2]],np.diag([1.,1e-12,1e-6]),np.diag([1e-100,1e-100,1e-100])])
H=np.concatenate([H,extra]);o,t=native_inverse(sol,H);print('G4A synthetic',backend,audit_inverse(H,o))
for mat,reason in [(np.diag([1.,1.,0.]),'singular'),(np.diag([1.,1.,-1.]),'nonpositive'),(np.array([[1.,2.,0.],[0.,1.,0.],[0.,0.,1.]]),'nonpositive'),(np.diag([1.,np.nan,1.]),'nonfinite'),(np.diag([1.,np.inf,1.]),'nonfinite')]:
 try:native_inverse(sol,np.stack([np.eye(3),mat]));raise AssertionError('invalid block accepted')
 except RuntimeError as e:assert reason in str(e) and 'free node 1' in str(e),str(e)
X0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1],[.3,.3,-1.]])
E=np.array([[0,1,2,3],[0,2,1,4]],np.int32);n=len(X0);mask=np.array([0,6],np.int32);dist=np.ones((2,27));worst=np.zeros(5)
for scale in (1.,.01,.001):
 R,_=np.linalg.qr(rng.normal(size=(3,3)));R[:,0]*=np.linalg.det(R);X=(X0@np.diag([1.,scale,2.]))@R
 for compact in (False,True):
  obj=Native(X,E,mask,ElementParams(.01,1.,1.,1.,1),backend,dist,True,compact=compact,fast_interior=2)
  for _ in range(2):
   m,_,_=obj.flow(rng.normal(size=3*n),rng.uniform(.001,.02,n),rng.uniform(.001,.03,n));A=m[0].toarray();nb=obj.last_nodal_blocks if compact else np.stack([A[np.ix_(i+n*np.arange(3),i+n*np.arange(3))] for i in range(n)])
   o,t=native_inverse(sol,nb);worst=np.maximum(worst,audit_inverse(nb,o));assert np.array_equal(o[1],o[1].transpose(0,2,1))
  obj.lib.rans_flow_reset()
print('PASS G4A actual assembled blocks (rotated / 1000:1 affine stretch), invalid-input checks; max errors',worst)
