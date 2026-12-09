import sys,pathlib,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams,ROOT
from host_memory import slots,colors_bounded,wall_keys
from run_pipe import colors
from scipy.sparse import csr_matrix
rng=np.random.default_rng(123)
backend='gpu' if ct.CDLL(str(ROOT/'build/librans.so')).rans_is_cuda() else 'cpu'
X=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1],[.3,.3,-1.]])
E=np.array([[0,1,2,3],[0,2,1,4]],np.int32);mask=np.array([0,6],np.int32);n=len(X)
p=ElementParams(.01,1.,1.,1.,1);dist=np.ones((len(E),27));fields=[(rng.normal(size=3*n),rng.uniform(.001,.02,n),rng.uniform(.001,.03,n)) for _ in range(2)]
assert np.array_equal(wall_keys(mask),np.flatnonzero((mask[:,None] & (1<<np.arange(4)))!=0))
worst=0.
def check(a,b):
 global worst
 e=np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30);worst=max(worst,e);assert e<3e-12,e
for compact in (False,True):
 ref=Native(X,E,mask,p,backend,dist,True,compact=compact,fast_interior=2)
 lean=Native(X,E,mask,p,backend,dist,True,compact=compact,fast_interior=2,host_lean=True)
 assert lean.pattern[1] is lean.pattern[2]
 for f in fields:
  a,r,w=ref.flow(*f);b,s,t=lean.flow(*f)
  for x,y in zip(a,b):
   assert np.array_equal(x.indptr,y.indptr) and np.array_equal(x.indices,y.indices);check(x.data,y.data)
  check(r,s);check(w,t)
  if compact:check(ref.last_nodal_blocks,lean.last_nodal_blocks)
  for x,y in zip(colors(a[0],n),colors_bounded(b[0],n,chunk=2)):assert np.array_equal(x,y)
  for mode in (0,1,2):
   u,nt,k=f;tau=np.full(n,.1);a0=ref.scalar(u,k,tau,mode);b0=lean.scalar(u,k,tau,mode)
   if mode==2:check(a0,b0)
   else:check(a0[0].data,b0[0].data);check(a0[1],b0[1])
 if compact:
  assert np.array_equal(ref.static_flow[3].indptr,lean.static_flow[3].indptr)
  assert np.array_equal(ref.static_flow[3].indices,lean.static_flow[3].indices)
  check(ref.static_flow[3].data,lean.static_flow[3].data)
 print('PASS M6G2 host graph / streamed static operators compact=',compact)
a=csr_matrix(np.array([[1,0,2],[0,3,0],[4,0,5.]]));b=csr_matrix(np.ones((3,3)));k=slots(a,b,chunk=1);assert np.array_equal(k,[0,2,4,6,8]);print('PASS bounded graph mapping; worst relative difference',worst)
