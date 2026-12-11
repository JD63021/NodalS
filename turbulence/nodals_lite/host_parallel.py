"""M6G3 CPU-only CSR operations. All numerical storage stays FP64."""
import ctypes as ct
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix
P=ct.c_void_p; I=ct.c_int

def ptr(x): return None if x is None else x.ctypes.data

def i32(x):return np.ascontiguousarray(x,dtype=np.int32)

class HostOps:
 def __init__(self,threads):
  self.threads=int(threads)
  if not 1<=self.threads<=256:raise ValueError('host_threads must be 1..256')
  self.lib=ct.CDLL(str(Path(os.environ.get('NODALS_CPU_OMP_LIBDIR',str(Path(__file__).resolve().parent/'build')))/'libhostcsr.so'))
  self.lib.host_csr_count.argtypes=[I,P,P,P,P,P,I];self.lib.host_csr_count.restype=None
  self.lib.host_csr_fill.argtypes=[I]+[P]*10+[I];self.lib.host_csr_fill.restype=None
  self.lib.host_pack_xyz.argtypes=[I,I]+[P]*6+[I];self.lib.host_pack_xyz.restype=I
  self.lib.host_actual_threads.argtypes=[I];self.lib.host_actual_threads.restype=I
  self.actual=self.lib.host_actual_threads(self.threads);self.maps={}
 def mapping(self,cols,n):
  if cols is None:return None
  # Cache only small DOF maps, keyed by exact fixed/free list identity.
  key=id(cols);v=self.maps.get(key)
  if v is not None and v[0] is cols and len(v[1])==n:return v[1]
  c=i32(cols)
  if len(c) and (c[0]<0 or c[-1]>=n or np.any(c[1:]<=c[:-1])):raise ValueError('free columns must be sorted and unique')
  m=np.full(n,-1,np.int32);m[c]=np.arange(len(c),dtype=np.int32);self.maps[key]=(cols,m);return m
 def reduce(self,A,rows=None,cols=None,bc=None):
  if not A.has_sorted_indices:raise ValueError('CSR must be sorted')
  nr=A.shape[0] if rows is None else len(rows);nc=A.shape[1] if cols is None else len(cols)
  r=None if rows is None else i32(rows);m=self.mapping(cols,A.shape[1]);rp=i32(A.indptr);ci=i32(A.indices);v=np.ascontiguousarray(A.data,dtype=np.float64)
  counts=np.empty(nr,np.int32);self.lib.host_csr_count(nr,ptr(r),ptr(rp),ptr(ci),ptr(m),ptr(counts),self.threads)
  total=int(counts.sum(dtype=np.int64));
  if total>np.iinfo(np.int32).max:raise OverflowError('reduced CSR exceeds int32')
  op=np.empty(nr+1,np.int32);op[0]=0;np.cumsum(counts,dtype=np.int32,out=op[1:]);del counts
  oc=np.empty(total,np.int32);ov=np.empty(total);action=None if bc is None else np.empty(nr);bc=None if bc is None else np.ascontiguousarray(bc,dtype=np.float64)
  self.lib.host_csr_fill(nr,ptr(r),ptr(rp),ptr(ci),ptr(v),ptr(m),ptr(op),ptr(oc),ptr(ov),ptr(bc),ptr(action),self.threads)
  return csr_matrix((ov,oc,op),shape=(nr,nc),copy=False),action
 def pack_xyz(self,B,nf):
  rp=i32(B.indptr);ci=i32(B.indices);v=np.ascontiguousarray(B.data,dtype=np.float64)
  if np.any(np.diff(rp)%3):raise ValueError('B component row lengths differ')
  op=rp//3;z=int(op[-1]);oc=np.empty(z,np.int32);xyz=np.empty(3*z)
  if self.lib.host_pack_xyz(B.shape[0],nf,ptr(rp),ptr(ci),ptr(v),ptr(op),ptr(oc),ptr(xyz),self.threads):raise ValueError('B component graphs differ')
  return csr_matrix((xyz[:z],oc,op),shape=(B.shape[0],nf),copy=False),xyz
 def linalg(self,fn,a):
  # Same NumPy LAPACK operation on independent nodal blocks; BLAS stays 1 thread.
  if self.threads==1 or len(a)<4096:return fn(a)
  out=np.empty((len(a),)+fn(a[:1]).shape[1:],dtype=np.float64)
  edges=np.linspace(0,len(a),min(self.threads,len(a))+1,dtype=int)
  def work(ab):
   i,j=ab;out[i:j]=fn(a[i:j])
  with ThreadPoolExecutor(max_workers=self.threads) as pool:list(pool.map(work,zip(edges[:-1],edges[1:])))
  return out
