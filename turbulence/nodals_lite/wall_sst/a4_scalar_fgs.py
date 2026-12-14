"""Independent scalar preconditioner; no change to adaptive wall or assembly libraries."""
import ctypes as ct
import hashlib,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
P=ct.c_void_p; I=ct.c_int; D=ct.c_double
ROOT=Path(__file__).resolve().parent

def ptr(a):return P(a.ctypes.data)
def arr(a,dtype):return np.ascontiguousarray(a,dtype=dtype)

class FGS:
    def __init__(self,backend='gpu',sweeps=1,libpath=None):
        self.sweeps=int(sweeps);assert 1<=self.sweeps<=8
        self.lib=ct.CDLL(str(libpath or ROOT/'build'/('liba4_scalar_fgs_'+backend+'.so')))
        assert self.lib.a4_fgs_is_cuda()==int(backend=='gpu')
        self.lib.a4_fgs_color.argtypes=[I,P,P,P];self.lib.a4_fgs_color.restype=I
        args=[I,I,P,P,P,P,I,P,P,I,P,P]
        self.lib.a4_fgs_apply.argtypes=args+[P,I];self.lib.a4_fgs_apply.restype=I
        self.lib.a4_fgs_bic.argtypes=args+[D,I,ct.POINTER(I),ct.POINTER(D),ct.POINTER(I),P,I];self.lib.a4_fgs_bic.restype=I
        self.cache={};self.breakdowns=0;self.calls=0;self.color_seconds=0.;self.last={}
    def pack(self,M):
        if not isinstance(M,csr_matrix):M=csr_matrix(M)
        if not M.has_canonical_format:M=M.copy();M.sum_duplicates();M.sort_indices()
        n=M.shape[0];assert M.shape==(n,n) and 0<n<2**31 and M.nnz<2**31
        rp=arr(M.indptr,'i4');ci=arr(M.indices,'i4');a=arr(M.data,'f8');d=arr(M.diagonal(),'f8')
        if not np.all(np.isfinite(d)&(d>0)):raise ValueError('FGS requires finite positive scalar diagonal')
        inv=1/d
        h=hashlib.blake2b(digest_size=16);h.update(rp);h.update(ci);key=(n,h.digest())
        if key not in self.cache:
            start=time.perf_counter();graph=csr_matrix((np.ones(len(ci),np.bool_),ci,rp),shape=(n,n));graph=(graph+graph.T).tocsr();graph.sort_indices();gr=arr(graph.indptr,'i4');gc=arr(graph.indices,'i4');color=np.empty(n,'i4');nc=self.lib.a4_fgs_color(n,ptr(gr),ptr(gc),ptr(color))
            if nc<=0:raise RuntimeError('FGS graph colouring failed: '+str(nc))
            ids=arr(np.argsort(color,kind='stable'),'i4');off=arr(np.r_[0,np.cumsum(np.bincount(color,minlength=nc))],'i4');self.cache[key]=(nc,off,ids);self.color_seconds+=time.perf_counter()-start
            print('SCALAR_MCFGS_COLOR',dict(rows=n,nnz=len(ci),colors=nc,min_color=int(np.diff(off).min()),max_color=int(np.diff(off).max()),sweeps=self.sweeps),flush=True)
        nc,off,ids=self.cache[key];self.last=dict(rows=n,nnz=len(ci),colors=nc)
        return M,(rp,ci,a,inv,off,ids),nc
    def _args(self,M,b,x):
        M,arrays,nc=self.pack(M);rp,ci,a,inv,off,ids=arrays;b=arr(b,'f8');x=arr(x,'f8').copy();n=M.shape[0]
        assert b.shape==x.shape==(n,)
        args=(n,len(ci),ptr(rp),ptr(ci),ptr(a),ptr(inv),nc,ptr(off),ptr(ids),self.sweeps,ptr(b),ptr(x));return args,arrays,b,x
    def apply(self,M,b):
        args,keep,b,x=self._args(M,b,np.zeros_like(b));msg=ct.create_string_buffer(1024)
        if self.lib.a4_fgs_apply(*args,msg,1024):raise RuntimeError(msg.value.decode())
        return x
    def solve(self,M,b,old,tol,cap):
        args,keep,b,x=self._args(M,b,old);it=I();rel=D();br=I();msg=ct.create_string_buffer(1024)
        if self.lib.a4_fgs_bic(*args,tol,cap,ct.byref(it),ct.byref(rel),ct.byref(br),msg,1024):raise RuntimeError(msg.value.decode())
        self.calls+=1;self.breakdowns+=bool(br.value)
        if br.value:print('SCALAR_MCFGS_BREAKDOWN',br.value,'iterations',it.value,'true_rtol',rel.value,flush=True)
        return x,it.value,rel.value

def install(Native,cfg):
    if cfg.get('scalar_preconditioner','mcfgs')!='mcfgs':return
    if cfg.get('g4d1',False):raise ValueError('MCFGS test requires existing host-restricted scalar path, g4d1=false; no silent fallback')
    solver=FGS(cfg.get('backend','gpu'),cfg.get('scalar_fgs_sweeps',1));original=Native.bic
    def bic(self,M,f,old,tol,cap):
        t=time.perf_counter();c0=solver.color_seconds;b0=solver.breakdowns
        y,it,rel=solver.solve(M,f,old,tol,cap)
        self.stats['scalar_fgs_color_seconds']=self.stats.get('scalar_fgs_color_seconds',0.)+solver.color_seconds-c0
        self.stats['scalar_fgs_calls']=self.stats.get('scalar_fgs_calls',0)+1
        self.stats['scalar_fgs_breakdowns']=self.stats.get('scalar_fgs_breakdowns',0)+solver.breakdowns-b0
        # Record only the timings here: the separate library has its own allocations.
        elapsed=time.perf_counter()-t;self.stats['scalar_solve']=self.stats.get('scalar_solve',0.)+elapsed
        self.stats['scalar_fgs_solve_seconds']=self.stats.get('scalar_fgs_solve_seconds',0.)+elapsed
        # The existing native peak counter excludes this library; conservative solver-array estimate.
        n=solver.last['rows'];nz=solver.last['nnz'];est=12*nz+100*n+4*(solver.last['colors']+2)
        self.stats['scalar_fgs_buffer_estimate_bytes']=max(self.stats.get('scalar_fgs_buffer_estimate_bytes',0),est)
        return y,it,rel
    Native.bic=bic
    print('SCALAR_MCFGS enabled for both k and tau; sweeps',solver.sweeps,'rtol',cfg['scalar_rtol'],'UR',cfg['relaxation'],flush=True)
