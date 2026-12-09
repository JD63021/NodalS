"""Frozen operator comparison, multiple active warps and a partial last CTA."""
import pathlib,sys,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from native import Native,ElementParams,ROOT
backend='gpu' if ct.CDLL(str(ROOT/'build/librans.so')).rans_is_cuda() else 'cpu'
rng=np.random.default_rng(505)
X0=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1],[.3,.3,-1.]])
E0=np.array([[0,1,2,3],[0,2,1,4]],np.int32)
for stretch in (1.,.001):
 X=np.concatenate([X0@np.diag([1.,stretch,2.])+[3*j,0,0] for j in range(5)])
 E=np.concatenate([E0+5*j for j in range(5)]);mask=np.tile(np.array([0,6],np.int32),5)
 n=len(X);dist=np.ones((len(E),27));fields=(rng.normal(size=3*n),rng.uniform(.001,.02,n),rng.uniform(.001,.03,n))
 p=ElementParams(.01,1.,1.,1.,1)
 for compact in (False,True):
  vals=[]
  for fast in (2,3):
   model=Native(X,E,mask,p,backend,dist,True,compact=compact,fast_interior=fast)
   m,r,w=model.flow(*fields);vals.append([*(a.data.copy() for a in m),r.copy(),w.copy(),*( [model.last_nodal_blocks.copy()] if compact else [])])
  errs=[np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30) for a,b in zip(*vals)]
  assert max(errs)<3e-11,errs
  print('G5A frozen operator',backend,'stretch',stretch,'compact',compact,'max relative',max(errs))
print('PASS G5A multiple warps / partial final CTA operator comparison')
