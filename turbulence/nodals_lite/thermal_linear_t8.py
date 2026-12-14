"""T8 linear solver adapter. Reuse T7 matrix without changing its physics."""
import ctypes as ct
from pathlib import Path
import time
import subprocess
import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parent
P=ct.c_void_p

def ptr(x):return x.ctypes.data_as(P)
def arr(x,dtype=np.float64):return np.ascontiguousarray(x,dtype=dtype)
class Desc(ct.Structure):
    _fields_=[('n',ct.c_int),('m',ct.c_int),('nnz',ct.c_int),('r',P),('c',P),('v',P)]

def coloring(A):
    # Symmetrize STRUCTURE, not values (advection matrix may be nonsymmetric).
    G=A.copy();G.data=np.ones(G.nnz,dtype=np.int32);G=(G+G.T).tocsr();n=G.shape[0];colors=np.full(n,-1,dtype=np.int32);mark=np.full(n,-1,dtype=np.int32)
    for i in range(n):
        adj=G.indices[G.indptr[i]:G.indptr[i+1]];used=colors[adj];mark[used[used>=0]]=i;c=0
        while mark[c]==i:c+=1
        colors[i]=c
    rows=np.repeat(np.arange(n),np.diff(A.indptr));bad=(rows!=A.indices)&(colors[rows]==colors[A.indices]);assert not np.any(bad),'invalid GS coloring'
    ids=arr(np.argsort(colors,kind='stable'),np.int32);off=arr(np.r_[0,np.cumsum(np.bincount(colors))],np.int32)
    return off,ids

def native_existing(A,b,tol,cap,c):
    path=c.get('existing_library')
    if path:path=ROOT/path
    else:
        paths=sorted((ROOT/'wall_sst/build').glob('librans_a4_adaptive_*.so'))
        paths=[p for p in paths if not p.stem.endswith('_cpu')]
        if not paths:raise FileNotFoundError('No existing A4 CUDA library; use native_mcgs or set existing_library')
        preferred=[p for p in paths if p.stem=='librans_a4_adaptive_full32'];path=(preferred or paths)[0]
    lib=ct.CDLL(str(path));lib.rans_is_cuda.restype=ct.c_int
    if lib.rans_is_cuda()!=1:raise RuntimeError('existing library is not CUDA')
    fn=lib.rans_bic;fn.argtypes=[Desc,P,P,P,ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),P,ct.c_int];fn.restype=ct.c_int
    r,idx,v=arr(A.indptr,np.int32),arr(A.indices,np.int32),arr(A.data);d=arr(A.diagonal());x=np.zeros_like(b);it=ct.c_int();rel=ct.c_double();msg=ct.create_string_buffer(1024);t=time.perf_counter()
    rc=fn(Desc(*A.shape,A.nnz,ptr(r),ptr(idx),ptr(v)),ptr(d),ptr(b),ptr(x),tol,cap,ct.byref(it),ct.byref(rel),ct.cast(msg,P),len(msg))
    if rc:raise RuntimeError(msg.value.decode())
    return x,dict(iterations=it.value,native_residual=rel.value,native_s=time.perf_counter()-t,library=str(path),colors=0)

def native_custom(A,b,tol,cap,c,backend,method):
    subprocess.run(['bash',str(ROOT/'thermal_native/build.sh'),backend],check=True)
    lib=ct.CDLL(str(ROOT/'build'/f'libthermal_t8_{backend}.so'));lib.thermal_is_cuda.restype=ct.c_int
    assert lib.thermal_is_cuda()==(backend=='gpu')
    t=time.perf_counter();off,ids=coloring(A) if method=='mcgs' else (arr([0],np.int32),arr([],np.int32));color_s=time.perf_counter()-t
    r,idx,v=arr(A.indptr,np.int32),arr(A.indices,np.int32),arr(A.data);d=arr(A.diagonal());x=np.zeros_like(b);it=ct.c_int();rel=ct.c_double();stats=np.zeros(4);msg=ct.create_string_buffer(1024)
    fn=lib.thermal_bic;fn.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,P,ct.c_int,P,P,ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),P,P,ct.c_int];fn.restype=ct.c_int
    rc=fn(A.shape[0],A.nnz,ptr(r),ptr(idx),ptr(v),ptr(d),ptr(b),ptr(x),len(off)-1,ptr(off),ptr(ids),int(c['gs_sweeps']),int(method=='mcgs'),tol,cap,ct.byref(it),ct.byref(rel),ptr(stats),ct.cast(msg,P),len(msg))
    if rc:raise RuntimeError(msg.value.decode())
    return x,dict(iterations=it.value,native_residual=rel.value,colors=len(off)-1,color_s=color_s,device_setup_s=float(stats[0]),native_s=float(stats[1]),peak_native_bytes=int(stats[2]),breakdown=int(stats[3]))

def solve_compare(A,b,fixed,values,c):
    # Same exact Dirichlet elimination as T7. Scale rows optionally; no equation change.
    theta=values.copy();free=np.setdiff1d(np.arange(len(b)),fixed);M=A[free][:,free].tocsr();M.sum_duplicates();M.eliminate_zeros();M.sort_indices();rhs=arr(b[free]-A[free]@theta)
    t=time.perf_counter();ref=spsolve(M.tocsc(),rhs);lu_s=time.perf_counter()-t
    if not np.isfinite(ref).all():raise RuntimeError('LU failed')
    perm=reverse_cuthill_mckee(M,symmetric_mode=False) if c.get('rcm',False) else np.arange(len(free));B=M[perm][:,perm].tocsr();f=rhs[perm];diag=B.diagonal()
    if np.any(diag<=0) or not np.isfinite(diag).all():raise RuntimeError('nonpositive thermal diagonal')
    if c.get('row_scale',True):B=(diags(1/diag)@B).tocsr();f=f/diag
    B.sort_indices();f=arr(f);tol=float(c['linear_rtol']);cap=int(c['linear_maxiter']);backend=c['thermal_backend'];method=c['preconditioner'];t=time.perf_counter()
    if method=='existing_jacobi':
        if backend!='gpu':raise ValueError('existing_jacobi requires GPU')
        y,stats=native_existing(B,f,tol,cap,c)
    elif method in ('mcgs','jacobi'):y,stats=native_custom(B,f,tol,cap,c,backend,method)
    else:raise ValueError('unknown preconditioner')
    total=time.perf_counter()-t;x=np.empty_like(y);x[perm]=y;theta[free]=x;res=A@theta-b;rel=float(np.linalg.norm(res[free])/max(np.linalg.norm(rhs),1e-300));err=float(np.linalg.norm(x-ref)/max(np.linalg.norm(ref),1e-300));maxerr=float(np.max(abs(x-ref)));lu_rel=float(np.linalg.norm(M@ref-rhs)/max(np.linalg.norm(rhs),1e-300));scaled_rel=float(np.linalg.norm(B@y-f)/max(np.linalg.norm(f),1e-300));stats.update(backend=backend,preconditioner=method,rows=M.shape[0],nnz=M.nnz,diagonal_ratio=float(diag.max()/diag.min()),row_scale=bool(c.get('row_scale',True)),rcm=bool(c.get('rcm',False)),lu_s=lu_s,lu_residual=lu_rel,iterative_total_s=total,scaled_true_residual=scaled_rel,unscaled_true_residual=rel,relative_temperature_error=err,max_temperature_error_K=maxerr,iterative_pass=bool(np.isfinite(x).all() and scaled_rel<=max(tol*5,1e-12) and rel<=float(c['true_residual_accept']) and err<=float(c['temperature_rel_accept'])))
    print('T8_LINEAR',stats,flush=True)
    return theta,res,free,rel,total,stats
