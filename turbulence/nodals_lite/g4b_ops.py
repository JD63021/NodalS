"""G4B symbolic CSR plans and transitional host ABI. No device pointers cross Python."""
import ctypes as ct
import time
import numpy as np
from scipy.sparse import csr_matrix
from run_pipe import Desc, P, arr, ptr, desc

def optional_ptr(x):return None if x is None else ptr(x)

class HostReduction(ct.Structure):
    _fields_=[('nr',ct.c_int),('rp',P),('out',P),('action',P)]

class ReductionPlans:
    def __init__(self,sol,host):
        self.sol=sol;self.host=host;self.plans={}
        sol.simple_g4b_reduce.argtypes=[Desc,ct.c_int]+[P]*7+[P,ct.c_int]
        sol.simple_g4b_reduce.restype=ct.c_int
    def plan(self,key,A,rows=None,cols=None):
        t=time.perf_counter();nr=A.shape[0] if rows is None else len(rows)
        if not A.has_sorted_indices:raise ValueError('G4B requires sorted CSR')
        p=self.plans.get(key)
        if p is None:
            ref,_=self.host.reduce(A,rows,cols);p=(A.shape,A.indptr,A.indices,rows,cols,ref.shape,ref.indptr,ref.indices);self.plans[key]=p;del ref
        else:
            shape,rp,ci,rr,cc,*_=p
            if shape!=A.shape or rr is not rows or cc is not cols or not (np.shares_memory(rp,A.indptr) or np.array_equal(rp,A.indptr)) or not (np.shares_memory(ci,A.indices) or np.array_equal(ci,A.indices)):
                raise ValueError('G4B symbolic plan changed: '+key)
        _,_,_,_,_,shape,op,oc=p;return shape,op,oc,time.perf_counter()-t
    def reduce(self,key,A,rows=None,cols=None,bc=None,audit=False):
        shape,op,oc,symbolic=self.plan(key,A,rows,cols);r=None if rows is None else arr(rows,np.int32);m=self.host.mapping(cols,A.shape[1]);nr=shape[0]
        out=np.empty(len(oc));act=None if bc is None else np.empty(nr);bv=None if bc is None else arr(bc);stats=np.zeros(7);keep=[];msg=ct.create_string_buffer(1024)
        if self.sol.simple_g4b_reduce(desc(A,keep),nr,optional_ptr(r),optional_ptr(m),ptr(op),optional_ptr(bv),ptr(out),optional_ptr(act),ptr(stats),msg,1024):raise RuntimeError(msg.value.decode())
        M=csr_matrix((out,oc,op),shape=shape,copy=False)
        audit_seconds=0.
        if audit:
            t=time.perf_counter();ref,ra=self.host.reduce(A,rows,cols,bc)
            if not (np.array_equal(ref.indptr,M.indptr) and np.array_equal(ref.indices,M.indices) and np.array_equal(ref.data,M.data)):
                raise RuntimeError('G4B reduced CSR mismatch '+key)
            if act is not None and not np.allclose(ra,act,rtol=2e-12,atol=2e-13):raise RuntimeError('G4B boundary action mismatch '+key)
            audit_seconds=time.perf_counter()-t
        return M,act,stats,symbolic,audit_seconds

    def fused_plan(self,m,uf,bc):
        t=0.;result=[];descs=[];r=arr(uf,np.int32);fm=self.host.mapping(uf,m[0].shape[1]);bv=arr(bc)
        for key,A,rows,cols,action in [('A',m[0],uf,uf,True),('BD',m[2],None,uf,True),('G',m[3],uf,None,False)]:
            shape,op,oc,ts=self.plan(key,A,rows,cols);t+=ts;out=np.empty(len(oc));act=np.empty(shape[0]) if action else None
            M=csr_matrix((out,oc,op),shape=shape,copy=False);result.append((M,act));descs.append(HostReduction(shape[0],ptr(op),ptr(out),optional_ptr(act)))
        return r,fm,bv,(HostReduction*3)(*descs),result,t
    def audit_fused(self,m,uf,bc,result):
        t=time.perf_counter()
        for (A,rows,cols,bv),(M,act) in zip([(m[0],uf,uf,bc),(m[2],None,uf,bc),(m[3],uf,None,None)],result):
            ref,ra=self.host.reduce(A,rows,cols,bv)
            if not (np.array_equal(ref.indptr,M.indptr) and np.array_equal(ref.indices,M.indices) and np.array_equal(ref.data,M.data)):raise RuntimeError('G4B fused CSR mismatch')
            if act is not None and not np.allclose(ra,act,rtol=2e-12,atol=2e-13):raise RuntimeError('G4B fused BC mismatch')
        return time.perf_counter()-t
