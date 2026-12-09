import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.sparse import csr_matrix,bmat
from host_parallel import HostOps
from pressure_cache import PressureCache
rng=np.random.default_rng(553);n=37
pat=rng.random((n,n))<.17;pat=pat|pat.T|np.eye(n,dtype=bool)
v=csr_matrix(pat.astype(float));A=bmat([[v]*3]*3,format='csr');B=bmat([[v]*3],format='csr');G=B.T.tocsr();free=np.sort(rng.choice(n,29,replace=False));uf=np.r_[free,free+n,free+2*n];host=HostOps(2);cache=PressureCache(host)
B.data=rng.normal(size=B.nnz);D=B.copy();B0,Bt0=cache.divergence(B,uf);b0,x0=cache.pack(B0,len(free));
for i in range(6):
    for M in (A,D,G):
        M.data[:]=rng.normal(size=M.nnz);M.data[::(i+2)]=0
    bc=rng.normal(size=3*n);bc[uf]=0
    for key,M,rr,cc,bv in [('A',A,uf,uf,bc),('D',D,None,uf,bc),('G',G,uf,None,None)]:
        X,b=cache.reduce(key,M,rr,cc,bv);Y,c=host.reduce(M,rr,cc,bv)
        assert np.array_equal(X.data,Y.data) and np.array_equal(X.indices,Y.indices) and np.array_equal(X.indptr,Y.indptr)
        if b is not None:assert np.array_equal(b,c)
        if key=='A':
            diag,nb=cache.blocks(X,len(free));assert np.array_equal(diag,X.diagonal());ix=np.arange(len(free));
            for a in range(3):
                for z in range(3):assert np.array_equal(nb[:,a,z],np.asarray(X[ix+a*len(free),ix+z*len(free)]).ravel())
    B1,Bt1=cache.divergence(B,uf);b1,x1=cache.pack(B1,len(free));assert B1 is B0 and Bt1 is Bt0 and b1 is b0 and x1 is x0
# Explicit zeros are allowed, changed topology rejected.
try:
    A2=A.copy();A2.eliminate_zeros();cache.reduce('A',A2,uf,uf,bc)
except ValueError:pass
else:raise AssertionError('changed graph was accepted')
print('PASS pressure cache: bitwise reduced values/actions/blocks across 6 changing fields, graph changes rejected; builds/hits',cache.builds,cache.hits,cache.nodal_builds,cache.nodal_hits,'bytes',cache.retained_bytes())
