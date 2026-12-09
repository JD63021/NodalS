"""Fixed symbolic Galerkin graph; native numerical sparse products. No per-product contribution map."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import cho_factor
from run_pipe import AMG,desc,ptr,Desc,P
import ctypes as ct
import time

def structure(a):
    a=a.copy();a.data=np.ones(a.nnz,dtype=bool);return a

def pattern(a,b):
    c=(structure(a)@structure(b)).tocsr();c.sort_indices();return csr_matrix((np.zeros(c.nnz),c.indices,c.indptr),shape=c.shape)

def align(a,graph):
    # Explicit zero entries are retained to keep graph independent of cancellations.
    a=a.tocsr();a.sort_indices()
    if np.array_equal(a.indptr,graph.indptr) and np.array_equal(a.indices,graph.indices):return a
    rr=np.repeat(np.arange(a.shape[0],dtype=np.int64),np.diff(a.indptr));gr=np.repeat(np.arange(graph.shape[0],dtype=np.int64),np.diff(graph.indptr));keys=gr*graph.shape[1]+graph.indices;source=rr*a.shape[1]+a.indices
    ix=np.searchsorted(keys,source)
    if np.any(ix>=len(keys)) or np.any(keys[ix]!=source):raise ValueError('matrix entries outside cached graph')
    vals=np.zeros(graph.nnz);vals[ix]=a.data;return csr_matrix((vals,graph.indices,graph.indptr),shape=graph.shape)

class CachedAMG:
    def __init__(self,S,lib,msg):
        base=AMG(S);self.P=base.P;self.A=base.A;self.D=base.D;self.coarse=base.coarse;self.R=[p.T.tocsr() for p in self.P];self.lib=lib;self.msg=msg;self.lib.galerkin_product.argtypes=[Desc,Desc,Desc,P,P,ct.c_int];self.graphs=[];self.symbolic_seconds=0.;self.numeric_seconds=0.;self.native_peak=0.
        start=time.perf_counter()
        for a,R,Pmat in zip(self.A,self.R,self.P):
            T=pattern(a,Pmat);C=pattern(R,T);self.graphs.append((T,C))
        self.symbolic_seconds=time.perf_counter()-start
    def product(self,a,b,g):
        keep=[];c=g.copy();c.data.fill(0);rc=self.lib.galerkin_product(desc(a,keep),desc(b,keep),desc(c,keep),ptr(c.data),self.msg,1024)
        if rc:raise RuntimeError(self.msg.value.decode())
        self.native_peak=max(self.native_peak,self.lib.rans_peak_bytes());return c
    def update(self,S):
        self.symbolic_seconds=self.numeric_seconds=0.;self.native_peak=0.;A=S;levels=[]
        for l,(R,Pmat) in enumerate(zip(self.R,self.P)):
            levels.append(A);start=time.perf_counter()
            if l>=len(self.graphs):
                T=pattern(A,Pmat);C=pattern(R,T);self.graphs.append((T,C))
            T,C=self.graphs[l];self.symbolic_seconds+=time.perf_counter()-start;start=time.perf_counter()
            try:
                tmp=self.product(A,Pmat,T);Ac=self.product(R,tmp,C)
            except RuntimeError as exc:
                if 'symbolic pattern incomplete' not in str(exc):raise
                tt=time.perf_counter();T=pattern(A,Pmat);C=pattern(R,T);self.graphs[l]=(T,C);self.graphs=self.graphs[:l+1];self.symbolic_seconds+=time.perf_counter()-tt;tmp=self.product(A,Pmat,T);Ac=self.product(R,tmp,C)
            A=((Ac+Ac.T)*.5).tocsr();self.numeric_seconds+=time.perf_counter()-start
        levels.append(A);self.A=levels;self.coarse=cho_factor(A.toarray());self.D=[]
        for a in self.A:
            d=a.diagonal();bound=np.max(np.asarray(abs(a).sum(axis=1)).ravel()/d);self.D.append(.85/max(1,bound)/d)
