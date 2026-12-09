import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.sparse import csr_matrix,bmat
from host_parallel import HostOps
rng=np.random.default_rng(271)
# Preserve explicitly stored zeros, empty rows, and sorted CSR structure.
n=97; m=83; dense=rng.normal(size=(n,m)); mask=rng.random((n,m))<.21; mask[3]=False; dense[5,10]=0;mask[5,10]=True
r,c=np.nonzero(mask);A=csr_matrix((dense[r,c],(r,c)),shape=(n,m));bc=rng.normal(size=m);rows=np.sort(rng.choice(n,59,replace=False));cols=np.sort(rng.choice(m,47,replace=False));
for threads in (1,4,16):
 h=HostOps(threads)
 for rr,cc in [(rows,cols),(None,cols),(rows,None),(None,None),(rows,np.array([],dtype=int))]:
  x,act=h.reduce(A,rr,cc,bc);y=A if rr is None else A[rr];ref=y if cc is None else y[:,cc];
  for a,b in [(x.indptr,ref.indptr),(x.indices,ref.indices),(x.data,ref.data),(act,y@bc)]:assert np.array_equal(a,b),(threads,rr is None,cc is None)
 bx=[csr_matrix((rng.normal(size=len(r)),(r,c)),shape=(n,m)) for i in range(3)];B=bmat([bx],format='csr');b0,xyz=h.pack_xyz(B,m)
 assert np.array_equal(b0.indptr,bx[0].indptr) and np.array_equal(b0.indices,bx[0].indices) and np.array_equal(xyz,np.concatenate([a.data for a in bx]))
 J=rng.normal(size=(10003,3,3));H=J@J.transpose(0,2,1)+np.eye(3)*.1
 for fn in (np.linalg.inv,np.linalg.eigvalsh):assert np.array_equal(h.linalg(fn,H),fn(H))
 print('PASS M6G3 CSR restriction, boundary RHS, B packing and batched LAPACK; requested/actual threads',threads,h.actual)
