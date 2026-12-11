#!/usr/bin/env python3
"""Freeze actual M1 channel operators; compare serial and CPU OpenMP SIMPLE/AMG."""
import argparse, ctypes as ct, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat
from audit_cpu_omp_m1 import mesh, Params as ElementParams
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'build/cpu_omp_m2'
sys.path.insert(0,str(ROOT))
from run_pipe import Desc, Level, Params, Result, P, ptr, arr, desc, AMG
from host_memory import colors_bounded


def graph(a):
    a=a.copy();a.data=np.ones(a.nnz,dtype=bool);return a

def timed(fn,repeats):
    ts=[];v=None
    for i in range(repeats+1):
        t=time.perf_counter();v=fn();dt=time.perf_counter()-t
        if i:ts.append(dt)
    return v,float(np.median(ts))

def checked(rc,msg):
    if rc:raise RuntimeError(msg.value.decode())

def freeze(a):
    X,cells=mesh(a.nx,a.ny,a.nz,1.2);E=cells[:,:4];n=len(X);ne=len(E)
    pat=coo_matrix((np.ones(ne*16),(np.repeat(E,4,axis=1).ravel(),np.tile(E,(1,4)).ravel())),shape=(n,n)).tocsr();pat.data[:]=0
    mats=[bmat([[pat]*3]*3,format='csr'),bmat([[pat]*3],format='csr'),bmat([[pat]*3],format='csr'),bmat([[pat]]*3,format='csr'),pat.copy()]
    keep=[];dd=(Desc*5)(*[desc(m,keep) for m in mats]);vv=(P*5)(*[ptr(m.data) for m in mats])
    x,y,z=X.T;u=arr(np.r_[1+.3*y+.1*z,.03*np.sin(x),.02*np.cos(x+y)]);nut=arr(1e-4*(1+.1*x+.2*z));k=arr(.01*(1+.2*y+.1*z))
    lib=ct.CDLL(str(ROOT/'build/cpu_omp_m1/librans_serial.so')); assert lib.rans_is_cuda()==0 and lib.rans_formulation_abi()==1
    fn=lib.rans_flow_advanced;fn.restype=ct.c_int;fn.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,ElementParams,ct.POINTER(Desc),ct.POINTER(P),P,P,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_int,P,P,P,ct.c_int]
    rhs=np.zeros(3*n);wall=np.zeros((sum(np.count_nonzero(cells[:,4]&(1<<j)) for j in range(4)),8));nb=np.zeros(9*n);times=np.zeros(11);msg=ct.create_string_buffer(1024)
    def assemble(v):
        checked(fn(n,ne,ptr(cells),ptr(X),ptr(u),ptr(nut),ptr(k),ElementParams(1e-5,1.,1.,1.,1,0),dd,vv,ptr(rhs),ptr(wall),v,0,0,-1,2,ptr(nb),ptr(times),msg,len(msg)),msg)
        return [m.copy() for m in mats]
    static=assemble(2);dynamic=assemble(1)
    A,B,D,G,C=dynamic;A.data+=static[0].data;B=static[1];D.data+=B.data;G.data+=B.T.tocsr().data
    # Inlet fixed, all other nodes free as in the wall-function formulation.
    free=np.flatnonzero(x>0);nf=len(free);uf=np.concatenate([free+i*n for i in range(3)])
    A=A[uf][:,uf].tocsr();B=B[:,uf].tocsr();D=D[:,uf].tocsr();G=G[uf].tocsr();Bt=B.T.tocsr()
    ix=np.arange(nf);blocks=np.empty((nf,3,3));diag=arr(A.diagonal())
    for i in range(3):
        for j in range(3):blocks[:,i,j]=np.asarray(A[ix+i*nf,ix+j*nf]).ravel()
    if np.any(diag<=0):raise RuntimeError('Nonpositive momentum diagonal')
    bs=[B[:,i*nf:(i+1)*nf].tocsr() for i in range(3)];b0=bs[0]
    assert all(np.array_equal(v.indptr,b0.indptr) and np.array_equal(v.indices,b0.indices) for v in bs)
    xyz=arr(np.concatenate([b.data for b in bs]));Sgraph=(graph(b0)@graph(b0).T+graph(C)).tocsr();Sgraph.sort_indices();Sgraph.data=np.zeros(Sgraph.nnz)
    er=arr(np.repeat(np.arange(n),np.diff(Sgraph.indptr)),np.int32);ckeys=er.astype(np.int64)*n+Sgraph.indices;cr=np.repeat(np.arange(n,dtype=np.int64),np.diff(C.indptr));cslots=np.searchsorted(ckeys,cr*n+C.indices);assert np.array_equal(ckeys[cslots],cr*n+C.indices)
    Sgraph.data[cslots]=C.data
    off,ids=colors_bounded(A,nf)
    # Frozen manufactured RHS from a smooth nontrivial velocity/pressure.
    target=arr(u[uf]);pstar=arr(.02*(4-x)+.003*np.sin(y+z));f=arr(A@target+G@pstar);g=arr(D@target-C@pstar)
    u0=arr(target*.9);p0=arr(pstar*.8)
    print(f'Frozen channel: {ne} tets, {n} pressure nodes, {nf} free velocity nodes, {len(off)-1} colours',flush=True)
    return A,B,D,G,C,Bt,blocks,diag,b0,xyz,Sgraph,er,off,ids,f,g,u0,p0


def main(a):
    OUT.mkdir(exist_ok=True,parents=True); A,B,D,G,C,Bt,blocks,diag,b0,xyz,Sgraph,er,off,ids,f,g,u0,p0=freeze(a);nf=len(blocks);msg=ct.create_string_buffer(1024)
    serial=ct.CDLL(str(OUT/'libsimple_serial.so'));omp=ct.CDLL(str(OUT/'libsimple_omp.so'));rserial=ct.CDLL(str(ROOT/'build/cpu_omp_m1/librans_serial.so'));romp=ct.CDLL(str(OUT/'librans_omp.so'))
    omp.nodals_m2_set_threads.argtypes=[ct.c_int];omp.nodals_m2_set_threads.restype=ct.c_int
    for lib in (serial,omp):
        assert lib.simple_is_cuda()==0
        lib.simple_nodal_inverse.argtypes=[ct.c_int,P,P,P,P,ct.c_int];lib.simple_nodal_inverse.restype=ct.c_int
        lib.simple_block_schur.argtypes=[Desc,P,P,ct.c_int,Desc,P,P,P,ct.c_int];lib.simple_block_schur.restype=ct.c_int
        lib.simple_solve.argtypes=[ct.POINTER(Desc),ct.POINTER(Level),ct.c_int,P,ct.c_int,P,P,P,P,P,P,P,Params,ct.POINTER(Result),ct.POINTER(ct.c_int),P,ct.c_int];lib.simple_solve.restype=ct.c_int
        lib.simple_profile.argtypes=[P];lib.simple_profile.restype=None
    for lib in (rserial,romp):
        lib.galerkin_product.argtypes=[Desc,Desc,Desc,P,P,ct.c_int];lib.galerkin_product.restype=ct.c_int
    blocks=arr(blocks);keep=[];bd=desc(b0,keep);cd=desc(Sgraph,keep)
    def inverse(lib):
        out=np.empty((2,nf,3,3));stats=np.zeros(7);checked(lib.simple_nodal_inverse(nf,ptr(blocks),ptr(out),ptr(stats),msg,len(msg)),msg);return out,float(stats[2])
    def schur(lib,inv):
        s=Sgraph.copy();checked(lib.simple_block_schur(bd,ptr(xyz),ptr(inv[1]),nf,cd,ptr(er),ptr(s.data),msg,len(msg)),msg);return s
    invref,_=inverse(serial);S=schur(serial,invref)
    ix=np.arange(nf);qr=np.broadcast_to((ix[:,None,None]+nf*np.arange(3)[None,:,None]),invref[1].shape);qc=np.broadcast_to((ix[:,None,None]+nf*np.arange(3)[None,None,:]),invref[1].shape)
    Q=coo_matrix((invref[1].ravel(),(qr.ravel(),qc.ravel())),shape=A.shape).tocsr();Sref=(C+B@Q@Bt).tocsr();err=float(np.linalg.norm((S-Sref).data)/max(np.linalg.norm(Sref.data),1e-30));print(f'Schur independent SciPy relative error {err:.3e}',flush=True)
    if not np.isfinite(err) or err>1e-10:raise RuntimeError('Native Schur differs from independent reference')
    # Same CPU AMG hierarchy for all solves: no coarsening changes in this milestone.
    amg=AMG(S);print('AMG levels:',[x.shape[0] for x in amg.A],flush=True)
    mats=(Desc*7)(*[desc(m,keep) for m in (A,B,D,G,C,Bt,S)]);levels=[];empty=csr_matrix((0,0))
    for i,m in enumerate(amg.A):
        last=i==len(amg.A)-1;pm=empty if last else amg.P[i];rm=empty if last else pm.T.tocsr();d=arr(amg.D[i],np.float32);coarse=arr(np.linalg.inv(m.toarray()),np.float32) if last else None;keep.extend([d,coarse]);levels.append(Level(desc(m,keep,np.float32),desc(pm,keep,np.float32),desc(rm,keep,np.float32),ptr(d),ptr(coarse) if last else None))
    ld=(Level*len(levels))(*levels)
    if not amg.P:raise RuntimeError('Test needs a nontrivial AMG hierarchy')
    # Exercise the actual cached-AMG numerical Galerkin product on the fine level.
    pm=amg.P[0].tocsr();T=(graph(S)@graph(pm)).tocsr();T.sort_indices();T.data=np.zeros(T.nnz);sd=desc(S,keep);pd=desc(pm,keep);td=desc(T,keep)
    def galerkin(lib):
        out=np.empty(T.nnz);checked(lib.galerkin_product(sd,pd,td,ptr(out),msg,len(msg)),msg);return out
    scales=(max(np.linalg.norm(f-A@u0-G@p0),1e-30),max(np.linalg.norm(D@u0-C@p0-g),1e-30));par=Params(0,2,a.pcg_cap,a.steps,.9,.7,a.ptol,*scales,0.)
    def solve(lib):
        u=u0.copy();p=p0.copy();res=(Result*a.steps)();done=ct.c_int();prof=np.zeros(3)
        checked(lib.simple_solve(mats,ld,len(levels),ptr(off),len(off)-1,ptr(ids),ptr(diag),ptr(invref),ptr(f),ptr(g),ptr(u),ptr(p),par,res,ct.byref(done),msg,len(msg)),msg);lib.simple_profile(ptr(prof))
        h=np.array([[r.rm,r.rc,r.mrel,r.pr,r.pcg,r.miss] for r in res[:done.value]])
        if done.value!=a.steps:raise RuntimeError('Unexpected SIMPLE step count')
        if np.any(h[:,5]):raise RuntimeError(f'Pressure PCG missed tolerance: {h[:,3]}')
        return {'u':u,'p':p,'history':h,'momentum_residual':A@u+G@p-f,'continuity_residual':D@u-C@p-g},float(prof[1]),float(prof[0])
    reports=[];base=None;passed=True
    for name,lib,rlib,t in [('serial_1',serial,rserial,1),('omp_1',omp,romp,1),(f'omp_{a.threads}',omp,romp,a.threads)]:
        actual=omp.nodals_m2_set_threads(t)
        if actual!=t:raise RuntimeError(f'Expected {t} threads, got {actual}')
        inv,it=timed(lambda:inverse(lib),a.repeats);q=inv[0]
        s,st=timed(lambda:schur(lib,q),a.repeats);prod,gt=timed(lambda:galerkin(rlib),a.repeats)
        solved,whole=timed(lambda:solve(lib),a.repeats);values,_,_=solved
        # Independently time kernel/setup medians, not a selected fastest repeat.
        profiles=[solve(lib)[1:] for _ in range(a.repeats)];sk,setup=np.median(profiles,axis=0)
        values.update(inverse=q,schur=s.data,galerkin=prod)
        if base is None:base={k:v.copy() for k,v in values.items()}
        checks={}
        for k,v in values.items():
            b=base[k];delta=v-b;rel=float(np.linalg.norm(delta)/max(np.linalg.norm(b),1e-30));mx=float(np.max(np.abs(delta)));lim=1e-11 if k in ('inverse','schur','galerkin') else 2e-6
            ok=bool(np.all(np.isfinite(v)) and rel<=lim)
            # Convergence iteration counts need not be identical under reductions; require all true residual checks to pass.
            if k=='history':
                d=delta[:,:4];rel=float(np.linalg.norm(d)/max(np.linalg.norm(b[:,:4]),1e-30));ok=bool(np.all(np.isfinite(v)) and rel<=2e-6 and not np.any(v[:,5]))
            checks[k]={'relative_l2':rel,'max_abs':mx,'pass':ok};passed &=ok
            print(f'{name:12} {k:22} rel={rel:.3e} maxabs={mx:.3e} {"PASS" if ok else "FAIL"}',flush=True)
        report={'name':name,'threads':actual,'timing_s':{'inverse_native':it,'schur_native':st,'galerkin_native':gt,'simple_kernel':float(sk),'simple_setup':float(setup),'simple_native_call_including_residual_checks':whole},'history':values['history'].tolist(),'checks':checks};reports.append(report);print(json.dumps(report['timing_s']),flush=True)
    speed={k:reports[0]['timing_s'][k]/max(reports[-1]['timing_s'][k],1e-30) for k in reports[0]['timing_s']}
    summary={'numerical_pass':passed,'speedup_serial_to_omp':speed,'amg_levels':[m.shape[0] for m in amg.A],'schur_scipy_relative_error':err,'runs':reports};(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('M2', 'PASS' if passed else 'FAIL',json.dumps(speed),flush=True)
    if not passed:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=16);p.add_argument('--nx',type=int,default=48);p.add_argument('--ny',type=int,default=16);p.add_argument('--nz',type=int,default=16);p.add_argument('--repeats',type=int,default=3);p.add_argument('--steps',type=int,default=3);p.add_argument('--ptol',type=float,default=1e-3);p.add_argument('--pcg-cap',type=int,default=150);a=p.parse_args()
    if min(a.threads,a.nx,a.ny,a.nz,a.repeats,a.steps,a.pcg_cap)<1 or not 0<a.ptol<1:p.error('invalid test parameters')
    main(a)
