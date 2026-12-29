#!/usr/bin/env python3
"""Frozen momentum assembly test, actual rans_flow_advanced native ABI."""
import argparse, ctypes as ct, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'build/cpu_omp_m1'
P = ct.c_void_p
class Desc(ct.Structure):
    _fields_=[('n',ct.c_int),('m',ct.c_int),('nnz',ct.c_int),('r',P),('c',P),('v',P)]
class Params(ct.Structure):
    _fields_=[('nu',ct.c_double),('gd',ct.c_double),('supg',ct.c_double),('pspg',ct.c_double),('bf',ct.c_int),('formulation',ct.c_int)]
def ptr(x): return x.ctypes.data

def mesh(nx,ny,nz,ratio):
    # Unit-length channel, two side-wall directions, smoothly graded in z.
    # 6 conforming Freudenthal tetrahedra per brick.
    z=np.r_[0.,np.cumsum(ratio**np.minimum(np.arange(nz),np.arange(nz)[::-1]))]; z/=z[-1]
    X=np.stack(np.meshgrid(np.linspace(0,4,nx+1),np.linspace(0,1,ny+1),z,indexing='ij'),axis=-1).reshape(-1,3)
    ids=np.arange(len(X),dtype=np.int32).reshape(nx+1,ny+1,nz+1)
    a=ids[:-1,:-1,:-1].ravel(); b=ids[1:,:-1,:-1].ravel(); c=ids[:-1,1:,:-1].ravel(); d=ids[:-1,:-1,1:].ravel()
    e=ids[1:,1:,:-1].ravel(); f=ids[1:,:-1,1:].ravel(); g=ids[:-1,1:,1:].ravel(); h=ids[1:,1:,1:].ravel()
    E=np.stack([np.stack(t,axis=1) for t in [(a,b,e,h),(a,b,f,h),(a,c,e,h),(a,c,g,h),(a,d,f,h),(a,d,g,h)]],axis=1).reshape(-1,4)
    q=X[E]; det=np.einsum('ij,ij->i',q[:,1]-q[:,0],np.cross(q[:,2]-q[:,0],q[:,3]-q[:,0])); neg=det<0
    E[neg,1],E[neg,2]=E[neg,2].copy(),E[neg,1].copy()
    if np.any(det==0): raise RuntimeError('degenerate mesh')
    mask=np.zeros(len(E),np.int32)
    for f in range(4):
        face=X[E[:,[j for j in range(4) if j!=f]]]
        wall=np.any(np.stack([np.all(face[:,:,axis]==v,axis=1) for axis in (1,2) for v in (0.,1.)]),axis=0)
        mask|=wall.astype(np.int32)<<f
    return np.ascontiguousarray(X),np.ascontiguousarray(np.c_[E,mask],dtype=np.int32)

def worker(a):
    from scipy.sparse import coo_matrix, bmat
    X,cells=mesh(a.nx,a.ny,a.nz,a.grading); E=cells[:,:4]; n=len(X); ne=len(E)
    nwall=sum(np.count_nonzero(cells[:,4]&(1<<j)) for j in range(4))
    p=coo_matrix((np.ones(ne*16), (np.repeat(E,4,axis=1).ravel(),np.tile(E,(1,4)).ravel())),shape=(n,n)).tocsr();p.data[:]=0
    mats=[bmat([[p]*3]*3,format='csr'),bmat([[p]*3],format='csr'),bmat([[p]*3],format='csr'),bmat([[p]]*3,format='csr'),p.copy()]
    for m in mats:
        m.sort_indices();m.indptr=np.ascontiguousarray(m.indptr,dtype=np.int32);m.indices=np.ascontiguousarray(m.indices,dtype=np.int32);m.data=np.ascontiguousarray(m.data,dtype=np.float64)
    dd=(Desc*5)(*[Desc(*m.shape,m.nnz,ptr(m.indptr),ptr(m.indices),ptr(m.data)) for m in mats]); vv=(P*5)(*[ptr(m.data) for m in mats])
    x,y,z=X.T; u=np.ascontiguousarray(np.r_[1.0+0.3*y+0.1*z,0.03*np.sin(x),0.02*np.cos(x+y)]); nut=np.ascontiguousarray(1e-4*(1+0.1*x+0.2*z)); k=np.ascontiguousarray(0.01*(1+0.2*y+0.1*z))
    lib=ct.CDLL(str(OUT/('librans_serial.so' if a.worker=='serial' else 'librans_omp.so')))
    assert lib.rans_is_cuda()==0 and lib.rans_formulation_abi()==1
    team=1 if a.worker=='serial' else lib.nodals_cpu_omp_team()
    if team != a.threads: raise RuntimeError(f'Expected {a.threads} threads, got {team}')
    fn=lib.rans_flow_advanced;fn.restype=ct.c_int;fn.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,Params,ct.POINTER(Desc),ct.POINTER(P),P,P,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_int,P,P,P,ct.c_int]
    rhs=np.zeros(3*n); wall=np.zeros((nwall,8)); nb=np.zeros(9*n); times=np.zeros(11); msg=ct.create_string_buffer(1024)
    params=Params(1e-5,1.,1.,1.,1,0)
    result={}; timing={}
    for variant,label in ((2,'static'),(1,'dynamic')):
        ts=[]; whole=[]
        for i in range(a.repeats+1):
            times.fill(0);msg.value=b'';t=time.perf_counter()
            status=fn(n,ne,ptr(cells),ptr(X),ptr(u),ptr(nut),ptr(k),params,dd,vv,ptr(rhs),ptr(wall),variant,0,0,-1,2,ptr(nb),ptr(times),msg,len(msg))
            if status: raise RuntimeError(msg.value.decode())
            if i: ts.append(float(times[2]));whole.append(time.perf_counter()-t)
        timing[label]={'kernel_s':float(np.median(ts)),'native_call_s':float(np.median(whole))}
        for name,m in zip('ABDGC',mats): result[f'{label}_{name}']=m.data.copy()
        result[f'{label}_rhs']=rhs.copy()
        if variant==1: result['dynamic_wall']=wall.copy()
    if not nwall or not np.any(result['dynamic_wall'][:,5]): raise RuntimeError('No nonzero wall traction exercised')
    if not all(np.all(np.isfinite(v)) for v in result.values()): raise RuntimeError('non-finite result')
    name=f'{a.worker}_{a.threads}';np.savez(OUT/f'{name}.npz',**result)
    report={'name':name,'threads':team,'nodes':n,'tets':ne,'wall_faces':int(nwall),'timing':timing}
    (OUT/f'{name}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

def main(a):
    if a.worker: return worker(a)
    opts=['--nx',str(a.nx),'--ny',str(a.ny),'--nz',str(a.nz),'--grading',str(a.grading),'--repeats',str(a.repeats)]
    runs=[('serial',1),('omp',1),('omp',a.threads)]
    for mode,t in runs:
        env=dict(os.environ,OMP_NUM_THREADS=str(t),OMP_DYNAMIC='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,__file__,*opts,'--worker',mode,'--threads',str(t)],env=env,check=True)
    base=np.load(OUT/'serial_1.npz'); reports=[]; passed=True
    for mode,t in runs:
        name=f'{mode}_{t}'; r=json.loads((OUT/f'{name}.json').read_text()); data=np.load(OUT/f'{name}.npz'); checks={}
        for key in base.files:
            x=base[key];y=data[key];diff=np.abs(x-y); scale=float(np.max(np.abs(x))) if x.size else 0.; maxabs=float(np.max(diff)) if diff.size else 0.
            rel=float(np.linalg.norm(diff)/max(np.linalg.norm(x),1e-300)); lim=1e-11*scale+1e-14
            ok=bool(np.all(np.isfinite(y)) and maxabs<=lim and rel<=1e-10) if scale else bool(maxabs<=1e-14)
            checks[key]={'relative_l2':rel,'max_abs':maxabs,'max_abs_limit':lim,'pass':ok};passed &= ok
            print(f'{name:12} {key:18} relL2={rel:.3e} maxabs={maxabs:.3e} {"PASS" if ok else "FAIL"}')
        r['checks']=checks;reports.append(r)
    print('\nMedian assembly times (seconds; excludes copies):')
    for r in reports:
        print(f"{r['name']:12} static={r['timing']['static']['kernel_s']:.6f} dynamic={r['timing']['dynamic']['kernel_s']:.6f} native dynamic={r['timing']['dynamic']['native_call_s']:.6f}")
    speed=reports[0]['timing']['dynamic']['kernel_s']/max(reports[-1]['timing']['dynamic']['kernel_s'],1e-30)
    speed_omp=reports[1]['timing']['dynamic']['kernel_s']/max(reports[-1]['timing']['dynamic']['kernel_s'],1e-30)
    summary={'numerical_pass':passed,'dynamic_speedup_serial_to_omp':speed,'dynamic_speedup_omp1_to_ompN':speed_omp,'runs':reports}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(f'NUMERICAL {"PASS" if passed else "FAIL"}; speedup serial -> {a.threads}T = {speed:.3f}x; OMP1 -> {a.threads}T = {speed_omp:.3f}x')
    if not passed: raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--nx',type=int,default=48);p.add_argument('--ny',type=int,default=16);p.add_argument('--nz',type=int,default=16);p.add_argument('--grading',type=float,default=1.2);p.add_argument('--repeats',type=int,default=3);p.add_argument('--threads',type=int,default=16);p.add_argument('--worker',choices=['serial','omp']);a=p.parse_args()
    if min(a.nx,a.ny,a.nz,a.repeats,a.threads)<1 or a.grading<1: p.error('positive counts and grading >=1 required')
    main(a)
