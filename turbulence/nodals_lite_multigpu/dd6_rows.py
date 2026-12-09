"""Owner-row CSR on host: never assemble a single global CSR. Global column IDs
are temporary host labels; device sessions receive compressed local columns.
The coordinator still holds both row blocks and full fields (DD6A, not MPI DD6B).
"""
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix,vstack,hstack

class Rows:
    def __init__(self,blocks,owner,ncol):
        self.owner=np.asarray(owner);self.ids=[np.flatnonzero(self.owner==i) for i in (0,1)];self.blocks=[b.tocsr() for b in blocks];self.shape=(len(owner),ncol)
        self.pos=np.empty(len(owner),np.int32)
        for i,v in enumerate(self.ids):
            assert self.blocks[i].shape==(len(v),ncol)
            self.blocks[i].sum_duplicates();self.blocks[i].eliminate_zeros();self.blocks[i].sort_indices();self.pos[v]=np.arange(len(v))
    @property
    def nnz(self):return sum(b.nnz for b in self.blocks)
    @property
    def bytes(self):return sum(b.data.nbytes+b.indices.nbytes+b.indptr.nbytes for b in self.blocks)
    def __getitem__(self,ids):
        ids=np.asarray(ids,dtype=np.int64); assert ids.ndim==1
        # Fast path for owned rows; other requests are overlap subsets.
        rank=self.owner[ids];l=[np.flatnonzero(rank==i) for i in (0,1)]
        if not len(l[1]):return self.blocks[0][self.pos[ids]]
        if not len(l[0]):return self.blocks[1][self.pos[ids]]
        a=vstack([self.blocks[i][self.pos[ids[l[i]]]] for i in (0,1)],format='csr');return a[np.argsort(np.concatenate(l))]
    def __matmul__(self,x):
        out=np.empty((self.shape[0],)+np.shape(x)[1:],dtype=np.float64)
        for i,v in enumerate(self.ids):out[v]=self.blocks[i]@x
        return out
    def transpose_mv(self,x):
        return sum(b.T@x[v] for b,v in zip(self.blocks,self.ids))
    def diagonal(self):
        assert self.shape[0]==self.shape[1];d=np.empty(self.shape[0])
        for b,v in zip(self.blocks,self.ids):d[v]=np.asarray(b[np.arange(len(v)),v]).ravel()
        return d
    def restrict(self,rows,cols):
        rows=np.asarray(rows);cols=np.asarray(cols);owner=self.owner[rows];return Rows([self[rows[owner==i]][:,cols] for i in (0,1)],owner,len(cols))
    def component_diagonal(self,n):
        assert self.shape==(3*n,3*n);out=[]
        for b,ids in zip(self.blocks,self.ids):
            q=b.tocoo();keep=ids[q.row]//n==q.col//n;out.append(coo_matrix((q.data[keep],(q.row[keep],q.col[keep])),shape=b.shape).tocsr())
        return Rows(out,self.owner,3*n)

def assemble(contributions,owner,ncol):
    """Route contributions by global row ownership before constructing CSR."""
    ids=[np.flatnonzero(owner==i) for i in (0,1)];pos=np.empty(len(owner),np.int32)
    for v in ids:pos[v]=np.arange(len(v))
    blocks=[csr_matrix((len(v),ncol)) for v in ids]
    for M,rows,cols in contributions:
        q=M.tocoo();rr=rows[q.row];cc=cols[q.col];who=owner[rr]
        for i in (0,1):
            sel=who==i;z=coo_matrix((q.data[sel],(pos[rr[sel]],cc[sel])),shape=blocks[i].shape).tocsr();blocks[i]=blocks[i]+z
    return Rows(blocks,owner,ncol)

def nodal_blocks(A,free,n):
    H=np.empty((len(free),3,3))
    for i in (0,1):
        pick=np.flatnonzero(A.owner[free]==i);f=free[pick]
        for a in range(3):
            rows=A.pos[f+a*n]
            for b in range(3):H[pick,a,b]=np.asarray(A.blocks[i][rows,f+b*n]).ravel()
    return H

def apply_q(Q,x):
    return np.einsum('iab,bi->ai',Q,x.reshape(3,len(Q))).ravel()

def schur(C,B,Q):
    """B_i Q B_j^T via component blocks. No full Q or S allocation."""
    nf=len(Q);BQ=[]
    for b in B.blocks:
        parts=[b[:,j*nf:(j+1)*nf] for j in range(3)]
        BQ.append(hstack([sum(parts[a].multiply(Q[:,a,j]) for a in range(3)) for j in range(3)],format='csr'))
    # Build four rectangular blocks, symmetrize exactly as DD5.
    s=[[ (C.blocks[i][:,C.ids[j]]+BQ[i]@B.blocks[j].T).tocsr() for j in (0,1)] for i in (0,1)]
    for i in (0,1):s[i][i]=(s[i][i]+s[i][i].T)*.5
    s[0][1]=(s[0][1]+s[1][0].T)*.5;s[1][0]=s[0][1].T.tocsr()
    perm=np.argsort(np.concatenate(C.ids));return Rows([hstack(s[i],format='csr')[:,perm] for i in (0,1)],C.owner,C.shape[1])
