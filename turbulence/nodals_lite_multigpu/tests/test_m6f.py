import sys,pathlib,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams,ROOT
from scipy.sparse import block_diag
rng=np.random.default_rng(613)
backend='gpu' if ct.CDLL(str(ROOT/'build/librans.so')).rans_is_cuda() else 'cpu'
X0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1],[.3,.3,-1.]])
E=np.array([[0,1,2,3],[0,2,1,4]],np.int32);n=len(X0);dist=np.ones((len(E),27))
worst={}
def check(name,a,b):
 a=np.asarray(a);b=np.asarray(b);rel=np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30);worst[name]=max(worst.get(name,0),rel);assert rel<3e-11,(name,rel)
for scale in (1.,.001):
 X=X0@np.diag([1.,scale,2.]);Q,_=np.linalg.qr(rng.normal(size=(3,3)));Q[:,0]*=np.linalg.det(Q);X=X@Q+np.array([2.,3.,-1.]);
 for mask in (np.array([0,6],np.int32),np.zeros(2,np.int32),np.array([1,6],np.int32)):
  for p in (ElementParams(.01,1.,1.,1.,1),ElementParams(.01,0.,0.,0.,1),ElementParams(.01,.4,.7,.3,0)):
   fields=[(rng.normal(size=3*n),rng.uniform(.001,.02,n),rng.uniform(.001,.03,n)) for _ in range(2)]
   ref=Native(X,E,mask,p,backend,dist,True,fast_interior=1);reference=[ref.flow(*f) for f in fields]
   for compact,fast in ((False,2),(True,2),(False,3),(True,3)):
    opt=Native(X,E,mask,p,backend,dist,True,persistent=True,compact=compact,fast_interior=fast)
    for f,(b,g,v) in zip(fields,reference):
     m,r,w=opt.flow(*f)
     if compact:
      diag=block_diag([b[0][a*n:(a+1)*n,a*n:(a+1)*n] for a in range(3)],format='csr');check('A compact',m[0].toarray(),diag.toarray());check('rhs compact',r,g-(b[0]-diag)@f[0]);check('nodal',opt.last_nodal_blocks,np.stack([b[0].toarray()[np.ix_(j+n*np.arange(3),j+n*np.arange(3))] for j in range(n)]))
     else:check('A',m[0].toarray(),b[0].toarray());check('rhs',r,g)
     for j in range(1,5):check('BDGC'[j-1],m[j].toarray(),b[j].toarray())
     check('wall',w,v)
    opt.lib.rans_flow_reset()
for k,v in worst.items():print('M6F',k,'max relative error',v)
print('PASS M6F exact affine moment, wall group, cross action and persistent refresh audits')
