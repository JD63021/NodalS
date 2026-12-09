import pathlib,sys,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.sparse import csr_matrix
from native import Native,ElementParams,ROOT
from host_parallel import HostOps
from g4b_ops import ReductionPlans
rng=np.random.default_rng(42);sol=ct.CDLL(str(ROOT/'build/libsimple.so'));backend='gpu' if sol.simple_is_cuda() else 'cpu';host=HostOps(2);plans=ReductionPlans(sol,host)
# Rectangular, full/row/column cuts, empty reduced rows, explicit zeros,
# nonzero prescribed boundary vector. Reuse plan with changed numerical data.
M=csr_matrix(np.array([[1.,0,3,2,0],[0,2,0,0,0],[0,0,0,0,0],[-1,2,4,0,6.]]));M.data[0]=0
rows=np.array([0,2,3],np.int32);cols=np.array([0,2,4],np.int32);bc=np.array([0.,1.5,0.,-2.,0.])
for name,rr,cc in [('all',None,None),('rows',rows,None),('cols',None,cols),('both',rows,cols),('empty',np.array([],np.int32),cols)]:
 for j in range(2):
  M.data*=1.25
  A,a,*_=plans.reduce(name,M,rr,cc,bc,True)
  ref,act=host.reduce(M,rr,cc,bc)
  assert np.array_equal(A.data,ref.data) and np.array_equal(A.indices,ref.indices) and np.allclose(a,act)
# Actual compact BF3 assembly. Independent GPU atomic assembly may vary slightly.
X0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1],[.3,.3,-1.]])
E=np.array([[0,1,2,3],[0,2,1,4]],np.int32);n=len(X0);mask=np.array([0,6],np.int32);dist=np.ones((2,27));worst=0.
for scale in (1.,.01,.001):
 R,_=np.linalg.qr(rng.normal(size=(3,3)));R[:,0]*=np.linalg.det(R);X=(X0@np.diag([1.,scale,2.]))@R
 kwargs=dict(optimized=True,compact=True,fast_interior=2,host_lean=True,host_threads=2)
 ref=Native(X,E,mask,ElementParams(.01,1.,1.,1.,1),backend,dist,**kwargs);new=Native(X,E,mask,ElementParams(.01,1.,1.,1.,1),backend,dist,**kwargs,g4b_backend='native',audit_g4b=True)
 uf=np.concatenate([np.array([1,2,3,4])+a*n for a in range(3)]);bc=np.zeros(3*n);bc[::n]=[.1,-.2,.3]
 for _ in range(2):
  u=rng.normal(size=3*n);nut=rng.uniform(.001,.02,n);k=rng.uniform(.001,.03,n)
  aa,f,w=ref.flow(u,nut,k);bb,g,z=new.flow(u,nut,k,reduce=(uf,bc));assert new.g4b_fused is not None;new.g4b_fused=None
  for a,b in [(a.data,b.data) for a,b in zip(aa,bb)]+[(f,g),(w,z),(ref.last_nodal_blocks,new.last_nodal_blocks)]:
   err=np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30);worst=max(worst,err);assert err<5e-11,(scale,err)
  for key,A,rr,cc,bv in [('A',bb[0],uf,uf,bc),('BD',bb[2],None,uf,bc),('G',bb[3],uf,None,None),('BD',bb[1],None,uf,None)]:new.reduce(key,A,rr,cc,bv)
print('PASS G4B cached BC graph / boundary actions / actual compact BF3 static add and cross action',backend,'max relative difference',worst)
