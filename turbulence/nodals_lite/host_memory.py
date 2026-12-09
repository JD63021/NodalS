"""M6G2: host-only CSR layout and low-temporary graph utilities."""
import resource
import numpy as np
from scipy.sparse import csr_matrix

def rss():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'): return int(line.split()[1])*1024
    return 0

def sample():
    return dict(rss_bytes=rss(), hwm_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)

def values_like(g, data=None):
    if data is None: data=np.zeros(g.nnz,dtype=np.float64)
    return csr_matrix((data,g.indices,g.indptr),shape=g.shape,copy=False)

def graph_only(g):
    return csr_matrix((np.ones(g.nnz,dtype=bool),g.indices,g.indptr),shape=g.shape,copy=False)

def slots(src,dst,chunk=8192):
    """Map a subset graph into a sorted superset. Temporary keys bounded by chunk."""
    assert src.shape==dst.shape
    n=src.shape[1]; out=np.empty(src.nnz,np.int32 if dst.nnz<=np.iinfo(np.int32).max else np.int64)
    for i in range(0,src.shape[0],chunk):
        j=min(i+chunk,src.shape[0]); a,b=src.indptr[i],src.indptr[j]; c,d=dst.indptr[i],dst.indptr[j]
        sk=np.repeat(np.arange(i,j,dtype=np.int64),np.diff(src.indptr[i:j+1]))*n+src.indices[a:b]
        dk=np.repeat(np.arange(i,j,dtype=np.int64),np.diff(dst.indptr[i:j+1]))*n+dst.indices[c:d]
        k=np.searchsorted(dk,sk)
        if np.any(k>=len(dk)) or not np.array_equal(dk[k],sk):raise ValueError('matrix entries outside cached graph')
        out[a:b]=k+c
    return out

def colors_bounded(A,n,chunk=8192):
    # Same greedy order as the old routine. Verify every stored edge, not only
    # numerically nonzero entries, in bounded chunks (structural graph safety).
    a=A[:n,:n].tocsr(); col=np.full(n,-1,np.int32)
    for i in range(n):
        used=set(col[a.indices[a.indptr[i]:a.indptr[i+1]]]); k=0
        while k in used:k+=1
        col[i]=k
    del a
    for i in range(0,A.shape[0],chunk):
        j=min(i+chunk,A.shape[0]); rr=np.repeat(np.arange(i,j,dtype=np.int32),np.diff(A.indptr[i:j+1]))%n; cc=A.indices[A.indptr[i]:A.indptr[j]]%n
        if np.any((rr!=cc)&(col[rr]==col[cc])):raise ValueError('invalid momentum coloring')
    groups=[np.flatnonzero(col==i) for i in range(col.max()+1)]
    return np.asarray(np.r_[0,np.cumsum([len(x) for x in groups])],np.int32),np.asarray(np.concatenate(groups),np.int32)

def wall_keys(mask):
    # Only expand actual wall tets, not the entire ne x 4 int64 mask.
    ids=np.flatnonzero(mask); a,b=np.nonzero((mask[ids,None] & (1<<np.arange(4,dtype=np.int32)))!=0)
    return 4*ids[a]+b
