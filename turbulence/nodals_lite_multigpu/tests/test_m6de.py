import sys,pathlib,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.sparse import block_diag
from native import Native,ElementParams,ROOT
rng=np.random.default_rng(56)
backend='gpu' if ct.CDLL(str(ROOT/'build/librans.so')).rans_is_cuda() else 'cpu'
# Two affine tetrahedra sharing a face. One has two wall faces.
X=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1],[.3,.3,-1.]])
E=np.array([[0,1,2,3],[0,2,1,4]],np.int32);mask=np.array([0,6],np.int32);n=len(X)
p=ElementParams(.01,1.,1.,1.,1);dist=np.ones((len(E),27));fields=[(rng.normal(size=3*n),rng.uniform(.001,.02,n),rng.uniform(.001,.03,n)) for _ in range(2)]
def rel(a,b):return np.linalg.norm(np.asarray(a)-np.asarray(b))/max(np.linalg.norm(b),1e-30)
def check(name,a,b):
 e=rel(a,b);print(name,e);assert e<3e-12,(name,e)
ref=Native(X,E,mask,p,backend,dist,True)
reference=[ref.flow(*f) for f in fields]
fast=Native(X,E,mask,p,backend,dist,True,persistent=True,fast_interior=True)
for i,f in enumerate(fields):
 m,r,w=fast.flow(*f);b,g,v=reference[i]
 for j in range(5):check(f'fast/persistent cycle {i+1} matrix {j}',m[j].toarray(),b[j].toarray())
 check('wall',w,v.reshape(-1,8)[fast.wall_keys]);check('rhs',r,g)
 assert fast.retained_flow>0
fast.lib.rans_flow_reset()
compact=Native(X,E,mask,p,backend,dist,True,persistent=True,compact=True,fast_interior=True)
for i,f in enumerate(fields):
 m,r,w=compact.flow(*f);b,g,v=reference[i];diag=block_diag([b[0][a*n:(a+1)*n,a*n:(a+1)*n] for a in range(3)],format='csr');cross=b[0]-diag
 check('compact diagonal',m[0].toarray(),diag.toarray());check('compact explicit cross rhs',r,g-cross@f[0]);check('compact true residual at assembly state',r-m[0]@f[0],g-b[0]@f[0]);check('compact nodal blocks',compact.last_nodal_blocks,np.stack([b[0].toarray()[np.ix_(j+n*np.arange(3),j+n*np.arange(3))] for j in range(n)]));check('compact walls',w,v.reshape(-1,8)[compact.wall_keys])
 for j in range(1,5):check(f'compact matrix {j}',m[j].toarray(),b[j].toarray())
 assert m[0].nnz*3==b[0].nnz
compact.lib.rans_flow_reset();print('PASS M6DE fast affine, persistent buffers, compact cross action and nodal blocks')
