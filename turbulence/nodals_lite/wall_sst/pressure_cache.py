"""Fixed topology host preparation. No lagged physical coefficients or GPU changes."""
import ctypes as ct
import numpy as np
from scipy.sparse import csr_matrix
from host_parallel import ptr,i32,P,I
from host_memory import values_like

def equal_graph(A,shape,rp,ci):
    # Full validation; avoid scanning source graphs shared with immutable mesh patterns.
    return A.shape==shape and (np.shares_memory(A.indptr,rp) or np.array_equal(A.indptr,rp)) and (np.shares_memory(A.indices,ci) or np.array_equal(A.indices,ci))

def same_ids(a,b):
    return a is b or (a is not None and b is not None and np.array_equal(a,b))

class PressureCache:
    def __init__(self,host):
        self.host=host;self.plans={};self.static=None;self.packed=None;self.nodal=None
        self.lib=host.lib
        self.lib.host_csr_values.argtypes=[I]+[P]*9+[I];self.lib.host_csr_values.restype=None
        self.lib.host_nodal_slots.argtypes=[I,P,P,P,I];self.lib.host_nodal_slots.restype=I
        self.lib.host_nodal_gather.argtypes=[I]+[P]*6+[I];self.lib.host_nodal_gather.restype=I
        self.builds=0;self.hits=0;self.nodal_builds=0;self.nodal_hits=0
    def reduce(self,key,A,rows,cols,bc=None):
        if not A.has_sorted_indices:raise ValueError('P1 requires sorted CSR')
        p=self.plans.get(key)
        if p is None:
            M,action=self.host.reduce(A,rows,cols,bc)
            if key=="D" and self.static is not None:
                B=self.static[2]
                if not equal_graph(M,B.shape,B.indptr,B.indices):raise ValueError("D and B graphs differ")
                M=values_like(B,M.data)
            # Store only topology, not a second copy of the changing numerical matrix.
            p=(A.shape,A.indptr,A.indices,rows,cols,M.shape,M.indptr,M.indices,None if rows is None else i32(rows),self.host.mapping(cols,A.shape[1]))
            self.plans[key]=p;self.builds+=1
            return M,action
        shape,rp,ci,rr,cc,osh,op,oc,r,m=p
        if not equal_graph(A,shape,rp,ci) or not same_ids(rows,rr) or not same_ids(cols,cc):raise ValueError('P1 fixed graph/DOFs changed: '+key)
        v=np.ascontiguousarray(A.data,dtype=np.float64);out=np.empty(len(oc));bc=None if bc is None else np.ascontiguousarray(bc,dtype=np.float64);action=None if bc is None else np.empty(osh[0])
        arp,aci=i32(A.indptr),i32(A.indices)
        self.lib.host_csr_values(osh[0],ptr(r),ptr(arp),ptr(aci),ptr(v),ptr(m),ptr(op),ptr(out),ptr(bc),ptr(action),self.host.threads)
        self.hits+=1
        return csr_matrix((out,oc,op),shape=osh,copy=False),action
    def divergence(self,Bf,uf):
        if self.static is None:
            B,_=self.host.reduce(Bf,None,uf);self.static=(Bf,uf.copy(),B,B.T.tocsr());self.builds+=1
        else:
            old,ids,B,Bt=self.static
            if old is not Bf or not same_ids(ids,uf):raise ValueError('P1 static divergence identity/DOFs changed')
            self.hits+=1
        return self.static[2:]
    def pack(self,B,nf):
        if self.packed is None:self.packed=(B,nf,*self.host.pack_xyz(B,nf));self.builds+=1
        else:
            if self.packed[0] is not B or self.packed[1]!=nf:raise ValueError('P1 packed divergence changed')
            self.hits+=1
        return self.packed[2:]
    def blocks(self,A,nf):
        if A.shape!=(3*nf,3*nf) or not A.has_sorted_indices:raise ValueError('P2 requires sorted coupled component-major CSR')
        rp,ci=i32(A.indptr),i32(A.indices);v=np.ascontiguousarray(A.data,dtype=np.float64)
        if self.nodal is None:
            s=np.empty((nf,3,3),np.int32)
            if self.lib.host_nodal_slots(nf,ptr(rp),ptr(ci),ptr(s),self.host.threads):raise ValueError('missing nodal block slot')
            self.nodal=s;self.nodal_builds+=1
        else:
            if self.nodal.shape!=(nf,3,3):raise ValueError('P2 free node count changed')
            self.nodal_hits+=1
        nb=np.empty((nf,3,3));diag=np.empty(3*nf)
        if self.lib.host_nodal_gather(nf,ptr(rp),ptr(ci),ptr(v),ptr(self.nodal),ptr(nb),ptr(diag),self.host.threads):raise ValueError('P2 cached nodal positions no longer valid')
        return diag,nb
    def retained_bytes(self):
        # Count cached arrays, excluding full source graphs and source B (already owned).
        # D's indices may be shared with B at call sites; count cache-owned buffers only.
        arrays=[]
        for p in self.plans.values():arrays.extend([p[6],p[7],p[8]])
        if self.static:
            arrays.append(self.static[1]);arrays.extend(v for M in self.static[2:] for v in (M.data,M.indptr,M.indices))
        if self.packed:arrays.extend([self.packed[2].indptr,self.packed[2].indices,self.packed[3]])
        if self.nodal is not None:arrays.append(self.nodal)
        unique={}
        for a in arrays:
            if a is not None:
                while isinstance(a.base,np.ndarray):a=a.base
                unique[id(a)]=a.nbytes
        return sum(unique.values())
