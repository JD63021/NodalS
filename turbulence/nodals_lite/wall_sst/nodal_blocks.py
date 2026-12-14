"""G4A native host bridge and opt-in NumPy reference audit."""
import ctypes as ct
import numpy as np
from run_pipe import P, ptr, arr

def native_inverse(sol, nb):
    nb=arr(nb)
    if nb.ndim!=3 or nb.shape[1:]!=(3,3): raise ValueError('expected (n,3,3) blocks')
    sol.simple_nodal_inverse.argtypes=[ct.c_int,P,P,P,P,ct.c_int]
    sol.simple_nodal_inverse.restype=ct.c_int
    out=np.empty((2,len(nb),3,3),dtype=np.float64); stats=np.zeros(7); msg=ct.create_string_buffer(1024)
    if sol.simple_nodal_inverse(len(nb),ptr(nb),ptr(out),ptr(stats),msg,1024): raise RuntimeError(msg.value.decode())
    return out,stats

def audit_inverse(nb, out, tol=5e-9):
    """Per-block error (not aggregate), scaled inverse residual and symmetry.
    Chunked to avoid a large audit workspace. Excluded from production benchmarks.
    """
    worst=np.zeros(5)
    for lo in range(0,len(nb),8192):
        h=nb[lo:lo+8192];r,q=out[:,lo:lo+8192];s=.5*h+.5*h.transpose(0,2,1)
        if np.any(np.linalg.eigvalsh(s)[:,0]<=0): raise RuntimeError('G4A audit: NumPy rejects SPD block')
        ref=np.linalg.inv(h);qref=np.linalg.inv(s);qref=.5*qref+.5*qref.transpose(0,2,1)
        def relative(a,b):
            return np.max(np.max(abs(a-b),axis=(1,2))/np.maximum(np.max(abs(b),axis=(1,2)),1e-300))
        def residual(a,b):
            return np.max(np.max(abs(a@b-np.eye(3)),axis=(1,2))/np.maximum(1.,np.linalg.norm(a,ord=np.inf,axis=(1,2))*np.linalg.norm(b,ord=np.inf,axis=(1,2))))
        vals=[relative(r,ref),relative(q,qref),residual(h,r),residual(s,q),relative(q,q.transpose(0,2,1))]
        worst=np.maximum(worst,vals)
    if not np.all(np.isfinite(worst)) or np.any(worst>tol): raise RuntimeError(f'G4A inverse parity failed {worst}')
    return worst
