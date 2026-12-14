import ctypes as ct, sys, pathlib, subprocess, json, time, argparse, tempfile
import numpy as np
from scipy.sparse import csr_matrix, diags
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference'))
from pipe import mesh
from simple import AMG
P=ct.c_void_p
class Desc(ct.Structure): _fields_=[('n',ct.c_int),('m',ct.c_int),('nnz',ct.c_int),('r',P),('c',P),('v',P)]
class Level(ct.Structure): _fields_=[('A',Desc),('P',Desc),('R',Desc),('d',P),('coarse_inv',P)]
class Params(ct.Structure): _fields_=[('mode',ct.c_int),('sweeps',ct.c_int),('cap',ct.c_int),('steps',ct.c_int),('damp',ct.c_double),('alpha',ct.c_double),('ptol',ct.c_double),('mscale',ct.c_double),('cscale',ct.c_double),('tol',ct.c_double)]
class Result(ct.Structure): _fields_=[('rm',ct.c_double),('rc',ct.c_double),('mrel',ct.c_double),('pr',ct.c_double),('pcg',ct.c_int),('miss',ct.c_int)]
def ptr(x): return x.ctypes.data_as(P)
def arr(x,dtype=np.float64): return np.ascontiguousarray(x,dtype=dtype)
def desc(a,keep,dtype=np.float64):
 a=a.tocsr(); a.sort_indices(); r=arr(a.indptr,np.int32); c=arr(a.indices,np.int32); v=arr(a.data,dtype); keep.extend([r,c,v]);return Desc(*a.shape,len(v),ptr(r),ptr(c),ptr(v))
def colors(A,n):
 a=A[:n,:n].tocsr(); col=np.full(n,-1,np.int32)
 for i in range(n):
  used=set(col[a.indices[a.indptr[i]:a.indptr[i+1]]]); k=0
  while k in used:k+=1
  col[i]=k
 rr,cc=A.nonzero();assert not np.any((rr%n!=cc%n)&(col[rr%n]==col[cc%n]))
 groups=[np.flatnonzero(col==i) for i in range(col.max()+1)]
 return arr(np.r_[0,np.cumsum([len(x) for x in groups])],np.int32),arr(np.concatenate(groups),np.int32)
def native_assembly(X,E,u,cfg,tmp):
 n=len(X);ne=len(E); inp=tmp/'input.bin';out=tmp/'output.bin'
 with inp.open('wb') as f:
  np.array([n,ne,0],np.int32).tofile(f);np.array([1/cfg['Re'],cfg['graddiv'],cfg['supg'],cfg['pspg']],np.float64).tofile(f);X.astype(np.float64).tofile(f);np.c_[E,np.zeros(ne,np.int32)].astype(np.int32).tofile(f);u.tofile(f);np.zeros(n).tofile(f);np.zeros(n).tofile(f)
 subprocess.run([str(ROOT/'build/tet_audit'),str(inp),str(out),cfg['backend']],check=True,stdout=subprocess.DEVNULL)
 matrices=[]
 with out.open('rb') as f:
  for nr,nc in [(3*n,3*n),(n,3*n),(n,3*n),(3*n,n),(n,n)]:
   nnz=int(np.fromfile(f,np.int32,1)[0]);r=np.fromfile(f,np.int32,nr+1);c=np.fromfile(f,np.int32,nnz);v=np.fromfile(f,np.float64,nnz);matrices.append(csr_matrix((v,c,r),shape=(nr,nc)))
 return matrices

def run(cfg):
 lib=ct.CDLL(str(ROOT/'build/libsimple.so'));assert lib.simple_is_cuda()==(cfg['backend']=='gpu'),'library/backend mismatch: rebuild'
 lib.simple_solve.argtypes=[ct.POINTER(Desc),ct.POINTER(Level),ct.c_int,P,ct.c_int,P,P,P,P,P,P,P,Params,ct.POINTER(Result),ct.POINTER(ct.c_int),P,ct.c_int];lib.simple_solve.restype=ct.c_int
 X,E,xy,tri,area,z=mesh(cfg['nr'],cfg['nz'],cfg['L']);n=len(X);ns=len(xy);J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);neg=np.linalg.det(J)<0;E[neg,1:3]=E[neg,1:3][:,::-1];J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);V=np.linalg.det(J)/6;grad=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J));rad=np.linalg.norm(xy,axis=1);wall=np.tile(np.isclose(rad,.5),len(z));bd=wall|(X[:,2]==0);uf=np.concatenate([np.flatnonzero(~bd)+a*n for a in range(3)]);nv=len(uf);nfree=nv//3
 flux=lambda v: float(np.sum(area*v[tri].mean(1)))
 bc=np.zeros(3*n);inlet=(rad<.5-1e-10).astype(float);inlet*=area.sum()/flux(inlet);bc[2*n:2*n+ns]=inlet;u=bc.copy();u[uf[2*nfree:]]=np.tile(2*(1-(2*rad)**2),len(z))[~bd];p=np.zeros(n);hist=[];amg=None;start=time.perf_counter();milestones={};converged=False;refresh=cfg['refresh'];tol=cfg['simple_rtol'];mode=cfg['momentum_mode'];assert mode in ('coupled','segregated');outdir=pathlib.Path(cfg['output']);outdir.mkdir(parents=True,exist_ok=True)
 def residual(blocks):
  A,B,D,G,C=blocks;return (A@u+G@p)[uf], D@u-C@p
 with tempfile.TemporaryDirectory() as t:
  tmp=pathlib.Path(t);blocks=native_assembly(X,E,u,cfg,tmp);rm0,rc0=residual(blocks);mscale=max(np.linalg.norm(rm0),1e-30);cscale=max(np.linalg.norm(rc0),1e-30)
  while len(hist)<cfg['simple_maxiter']:
   Af,Bf,Df,Gf,C=blocks;A=Af[uf][:,uf].tocsr();B=Bf[:,uf].tocsr();D=Df[:,uf].tocsr();G=Gf[uf].tocsr();Bt=B.T.tocsr();f=arr(-(Af@bc)[uf]);g=arr(-Df@bc);diag=arr(A.diagonal());assert np.all(diag>0),'nonpositive momentum diagonal';Q=diags(1/diag);S=(C+B@Q@Bt).tocsr();S=((S+S.T)*.5).tocsr();ix=np.arange(nfree);nb=np.empty((nfree,3,3));
   for a in range(3):
    for b in range(3):nb[:,a,b]=np.asarray(A[ix+a*nfree,ix+b*nfree]).ravel()
   qinv=np.zeros_like(nb);qinv[:,np.arange(3),np.arange(3)]=(1/diag).reshape(3,nfree).T;inv=arr(np.r_[np.linalg.inv(nb).ravel(),qinv.ravel()]);off,ids=colors(A,nfree)
   if amg is None:amg=AMG(S)
   else:amg.update(S)
   keep=[]; mats=(Desc*7)(*[desc(m,keep) for m in (A,B,D,G,C,Bt,S)]);levels=[];empty=csr_matrix((0,0))
   for i,a in enumerate(amg.A):
    last=i==len(amg.A)-1;pmat=empty if last else amg.P[i];rmat=empty if last else pmat.T;d=arr(amg.D[i],np.float32);coarse=arr(np.linalg.inv(a.toarray()),np.float32) if last else None;keep.extend([d,coarse]);levels.append(Level(desc(a,keep,np.float32),desc(pmat,keep,np.float32),desc(rmat,keep,np.float32),ptr(d),ptr(coarse) if last else None))
   ld=(Level*len(levels))(*levels);uv=arr(u[uf]);steps=min(refresh,cfg['simple_maxiter']-len(hist));par=Params(mode=='segregated',cfg['momentum_sweeps'],cfg['pressure_maxiter'],steps,cfg['momentum_damping'],cfg['pressure_relaxation'],cfg['pressure_rtol'],mscale,cscale,tol);res=(Result*steps)();done=ct.c_int();msg=ct.create_string_buffer(1024)
   status=lib.simple_solve(mats,ld,len(levels),ptr(off),len(off)-1,ptr(ids),ptr(diag),ptr(inv),ptr(f),ptr(g),ptr(uv),ptr(p),par,res,ct.byref(done),msg,1024)
   if status:raise RuntimeError(msg.value.decode())
   u[uf]=uv;blocks=native_assembly(X,E,u,cfg,tmp);r1,r2=residual(blocks);rm=float(np.linalg.norm(r1)/mscale);rc=float(np.linalg.norm(r2)/cscale)
   for j in range(done.value):
    h=res[j];hist.append(dict(it=len(hist)+1,frozen_mom=h.rm,frozen_cont=h.rc,predictor=h.mrel,pressure_rel=h.pr,pcg=h.pcg,pressure_miss=h.miss))
   hist[-1].update(momentum=rm,continuity=rc);k=len(hist);print(f'{mode} it={k} nonlinear_mom={rm:.3e} nonlinear_cont={rc:.3e} frozen_mom={hist[-1]["frozen_mom"]:.3e} pcg={hist[-1]["pcg"]} pressure={hist[-1]["pressure_rel"]:.3e}',flush=True)
   (outdir/'history.json').write_text(json.dumps(hist))
   if max(rm,rc)<.01 and '1e-2' not in milestones:milestones['1e-2']=k
   if max(rm,rc)<tol:converged=True;break
   if not np.isfinite(rm+rc) or max(rm,rc)>1e8:break
 uz=u[2*n:].reshape(-1,ns);pp=p.reshape(-1,ns);pm=np.array([flux(v)/area.sum() for v in pp]);Q=np.array([flux(v) for v in uz]);sel=(z>=.4*cfg['L'])&(z<=.8*cfg['L']);sl=-np.polyfit(z[sel],pm[sel],1)[0];hp=32/cfg['Re'];div=np.einsum('eia,eia->e',grad,u.reshape(3,-1).T[E]);data=dict(backend=cfg['backend'],mode=mode,converged=converged,iterations=len(hist),tets=len(E),nodes=n,colors=len(off)-1,amg_levels=[a.shape[0] for a in amg.A],momentum_rtol=rm,continuity_rtol=rc,milestones=milestones,pressure_iterations=sum(h['pcg'] for h in hist),pressure_misses=sum(h['pressure_miss'] for h in hist),slope_HP=hp,slope=float(sl),slope_error_pct=float(100*(sl/hp-1)),dp_total=float(pm[0]-pm[-1]),dp_HP=hp*cfg['L'],max_flux_error_pct=float(100*np.max(abs(Q/Q[0]-1))),div_rms=float(np.sqrt(np.sum(V*div**2)/V.sum())),seconds=time.perf_counter()-start,z=z.tolist(),pressure=pm.tolist(),bulk=(Q/area.sum()).tolist());(outdir/'result.json').write_text(json.dumps(data,indent=2));print(json.dumps({k:v for k,v in data.items() if not isinstance(v,list)},indent=2));return converged
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--backend',choices=['cpu','gpu']);a=p.parse_args();cfg=json.loads(pathlib.Path(a.case).read_text());
 if a.backend:cfg['backend']=a.backend;cfg['output']+='_'+a.backend
 sys.exit(0 if run(cfg) else 3)
