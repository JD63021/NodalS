"""DD4 frozen SST transport: two local assemblers, resident global BiCGStab.
Global CSR and wall distance on host are intentional intermediate setup/reference.
"""
import argparse, os, sys, time, pathlib, json, multiprocessing as mp, traceback
import numpy as np
from DD3 import build, globalize, rel, both, ROOT
from scipy.sparse import csr_matrix


def projection_raw(nat,u,k,tau):
    from run_pipe import desc,ptr,arr
    from host_memory import values_like
    u,k,tau=map(arr,(u,k,tau));m=values_like(nat.scalar_pattern);keep=[];d=desc(m,keep)
    rhs=np.zeros(nat.n);num=rhs.copy();den=rhs.copy()
    args=(nat.n,nat.ne,ptr(nat.cells),ptr(nat.x),ptr(u),ptr(k),ptr(tau),ptr(nat.dist),nat.p,d,2,ptr(m.data),ptr(rhs),ptr(num),ptr(den),nat.quad_mode)
    rc=nat.lib.rans_scalar_variant(*args,nat.msg,1024) if nat.dist_offsets is None else nat.lib.rans_scalar_packed(*args,ptr(nat.dist_offsets),nat.dist.size,nat.msg,1024)
    nat.check(rc);return num,den,float(nat.lib.rans_peak_bytes())


def worker(conn,backend,device):
    os.environ['CUDA_VISIBLE_DEVICES']=str(device) if backend=='gpu' else ''
    try:
        import ctypes as ct
        from native import Native,ElementParams
        from run_pipe import Desc,desc,ptr,arr,P
        lib=ct.CDLL(str(ROOT/'build/libdd4.so'));msg=ct.create_string_buffer(1024)
        lib.dd4_is_cuda.restype=ct.c_int;assert lib.dd4_is_cuda()==(backend=='gpu')
        lib.dd4_create.argtypes=[Desc,ct.c_int,P,P,P,P,ct.c_int];lib.dd4_create.restype=P
        lib.dd4_op.argtypes=[P,ct.c_int,P,P,ct.c_double,ct.c_double,P,ct.c_int];lib.dd4_op.restype=ct.c_int
        lib.dd4_bytes.restype=ct.c_double;lib.dd4_destroy.argtypes=[P];lib.dd4_destroy.restype=None
        nat=None;obj=None
        def make(data):
            X,E,mask,dist,off,cfg=data
            return Native(X,E,mask,ElementParams(cfg['nu'],cfg['graddiv'],cfg['supg'],cfg['pspg'],int(cfg['bf3'])),backend,dist,True,persistent=False,compact=False,fast_interior=2,compact_walls=True,dist_offsets=off,host_lean=True,host_threads=0)
        while True:
            cmd,data=conn.recv();start=time.perf_counter()
            if cmd=='stop':
                if obj:lib.dd4_destroy(obj)
                conn.send(('ok',None));break
            if cmd=='init':nat=make(data);result=None
            elif cmd in ('wall','scalar','project','reference'):
                if cmd=='reference':
                    geom,mode,u,k,tau,nut=data;use=make(geom)
                else:
                    mode,u,k,tau,nut=data;use=nat
                uv=np.ascontiguousarray(u.T).ravel()
                if mode==-1:
                    _,_,ws=use.flow(uv,nut,k);result=(use.wall_keys,ws,float(use.peak),time.perf_counter()-start)
                elif mode==2:
                    num,den,peak=projection_raw(use,uv,k,tau);result=(num,den,peak,time.perf_counter()-start)
                else:
                    M,f=use.scalar(uv,k,tau,mode);result=(M,f,float(max(use.phase_peak.get("scalar_assembly",0),use.phase_peak.get("static_scalar_setup",0))),time.perf_counter()-start)
                if cmd=='reference':del use
            elif cmd=='single_bic':
                A,b,x,tol,cap=data;y,it,rr=nat.bic(A,b,x,tol,cap);result=(y,it,rr,time.perf_counter()-start,float(nat.phase_peak.get('scalar_solve',0)))
            elif cmd=='setup':
                A,send,d,b=data;keep=[];send=arr(send,np.int32);d=arr(d);b=arr(b)
                if obj:lib.dd4_destroy(obj);obj=None
                obj=lib.dd4_create(desc(A,keep),len(send),ptr(send),ptr(d),ptr(b),msg,1024)
                if not obj:raise RuntimeError(msg.value.decode())
                n=A.shape[0];h=A.shape[1]-n;ns=len(send)
                result=dict(device=device,owned_rows=n,halo_columns=h,nnz=A.nnz,tracked_bytes=lib.dd4_bytes(),setup_seconds=time.perf_counter()-start)
            elif cmd=='op':
                mode,x,a,c=data;x=arr(x);ins=[n,h,0,0,h,0,0,h,0,0,h,0];outs=[ns,1,1,ns,1,1,ns,2,1,ns,1,n]
                assert len(x)==ins[mode],(mode,len(x),ins[mode]);z=np.empty(outs[mode]);rc=lib.dd4_op(obj,mode,ptr(x),ptr(z),a,c,msg,1024)
                if rc:raise RuntimeError(msg.value.decode())
                result=z
            elif cmd=='release':lib.dd4_destroy(obj);obj=None;result=None
            else:raise ValueError(cmd)
            conn.send(('ok',result))
    except BaseException:
        try:conn.send(('error',traceback.format_exc()))
        except Exception:pass
    finally:conn.close()

class Rank:
    def __init__(self,ctx,backend,device):
        self.conn,child=ctx.Pipe();self.proc=ctx.Process(target=worker,args=(child,backend,device));self.proc.start();child.close()
    def send(self,cmd,data):self.conn.send((cmd,data))
    def recv(self):
        status,data=self.conn.recv()
        if status!='ok':raise RuntimeError(data)
        return data
    def close(self):
        try:
            if self.proc.is_alive():self.send('stop',None);self.recv()
        except (EOFError,BrokenPipeError,OSError,RuntimeError):pass
        finally:
            self.conn.close();self.proc.join(timeout=5)
            if self.proc.is_alive():self.proc.terminate();self.proc.join()


def host_bic(A,b,x,tol,cap):
    x=x.copy();d=A.diagonal();r=b-A@x;rh=r.copy();p=np.zeros_like(r);v=p.copy();bn=np.linalg.norm(r);hist=[1. if bn else 0.];rho0=alpha=omega=1.;it=0
    while it<cap and hist[-1]>tol:
        rho=float(rh@r)
        if not np.isfinite(rho) or abs(rho)<1e-300:break
        beta=rho/rho0*alpha/omega if it else 0.;p=r+beta*(p-omega*v);ph=p/d;v=A@ph;den=float(rh@v)
        if not np.isfinite(den) or abs(den)<1e-300:break
        alpha=rho/den;s=r-alpha*v;x+=alpha*ph;it+=1;sr=float(np.linalg.norm(s)/bn);hist.append(sr)
        if sr<=tol:break
        sh=s/d;t=A@sh;tt=float(t@t)
        if tt<1e-300 or not np.isfinite(tt):break
        omega=float(t@s)/tt
        if not np.isfinite(omega) or abs(omega)<1e-300:break
        x+=omega*sh;r=s-omega*t;hist[-1]=float(np.linalg.norm(r)/bn);rho0=rho
    return x,hist,float(np.linalg.norm(b-A@x)/max(bn,1e-300))


def distributed(ranks,A,b,x,owner,tol,cap,repeat,audit=True):
    owned=[np.flatnonzero(owner==i) for i in (0,1)];assert all(len(v)>0 for v in owned)
    halos=[np.setdiff1d(A[v].indices,v) for v in owned];cols=[np.r_[v,h] for v,h in zip(owned,halos)]
    setups=[];d=A.diagonal()
    for i,v in enumerate(owned):
        assert np.all(owner[halos[1-i]]==i);M=A[v][:,cols[i]].tocsr();M.sort_indices();setups.append((M,np.searchsorted(v,halos[1-i]),d[v],b[v]))
    info=both(ranks,'setup',setups);empty=np.empty(0);base_norm=float(np.linalg.norm(b-A@x))
    def op(mode,inputs=None,a=0.,c=0.):return both(ranks,'op',[(mode,empty if inputs is None else inputs[i],a,c) for i in (0,1)])
    def add(v):return sum(float(z[0]) for z in v)
    def swap(v):return [v[1],v[0]]
    def solve():
        start=time.perf_counter();logical=0;scalar=0
        def exchange(mode,*args):
            nonlocal logical
            v=op(mode,*args);logical+=8*sum(map(len,v));return swap(v)
        def dotop(mode,inputs=None,a=0.,c=0.):
            nonlocal scalar
            v=op(mode,inputs,a,c);scalar+=8*sum(map(len,v));return add(v)
        halo=exchange(0,[x[v] for v in owned]);bn2=dotop(1,halo);hist=[1. if bn2 else 0.];rho0=alpha=omega=1.;it=0;breakdown=None
        while it<cap and hist[-1]>tol:
            rho=dotop(2)
            if not np.isfinite(rho) or abs(rho)<1e-300:breakdown='rho';break
            beta=rho/rho0*alpha/omega if it else 0.;halo=exchange(3,None,beta,omega);den=dotop(4,halo)
            if not np.isfinite(den) or abs(den)<1e-300:breakdown='alpha denominator';break
            alpha=rho/den;ss=dotop(5,None,alpha);it+=1;hist.append(float(np.sqrt(ss/bn2)))
            if hist[-1]<=tol:break
            halo=exchange(6);ttts=op(7,halo);scalar+=32;tt=sum(v[0] for v in ttts);ts=sum(v[1] for v in ttts)
            if tt<1e-300 or not np.isfinite(tt):breakdown='omega denominator';break
            omega=float(ts/tt)
            if not np.isfinite(omega) or abs(omega)<1e-300:breakdown='omega';break
            rr=dotop(8,None,omega);hist[-1]=float(np.sqrt(rr/bn2));rho0=rho
        halo=exchange(9);true2=dotop(10,halo);sec=time.perf_counter()-start
        parts=op(11);y=np.empty_like(x)
        for v,z in zip(owned,parts):y[v]=z
        true=float(np.sqrt(true2/bn2)) if bn2 else 0.;independent=float(np.linalg.norm(b-A@y)/max(base_norm,1e-300))
        if not np.isfinite(y).all() or not np.isfinite(true+independent):raise RuntimeError('nonfinite DD4 solution')
        # Near-zero initial residual can be dominated by different sparse summation order.
        if base_norm>1e-12*max(np.linalg.norm(b),1e-300):assert abs(independent-true)<1e-7*max(1.,true),(true,independent)
        return y,hist,true,independent,sec,breakdown,dict(logical_halo_bytes=logical,device_host_halo_bytes=2*logical,device_reduction_scalar_bytes=scalar,initial_owned_upload_bytes=8*len(x),final_owned_download_bytes=8*len(x),full_vector_transfers_inside_iterations=0)
    start=time.perf_counter();ref,hh,hr=host_bic(A,b,x,tol,cap) if audit else (None,[],None);ht=time.perf_counter()-start
    times=[];res=[];its=[];breakdowns=[];errs=[]
    for _ in range(repeat):
        y,h,true,independent,sec,bd,traffic=solve();times.append(sec);res.append(true);its.append(len(h)-1);breakdowns.append(bd);errs.append(rel(y,ref) if audit else 0.)
    both(ranks,'release',[None,None])
    out=dict(rank_setup=info,free_dofs=len(x),halo_dofs=list(map(len,halos)),initial_residual=base_norm,iterations=len(h)-1,history=h,true_relative_residual=true,independent_relative_residual=independent,repeat_true_residual_range=[min(res),max(res)],repeat_iteration_range=[min(its),max(its)],repeat=repeat,met=max(res)<=tol,breakdowns=sorted(set(str(v) for v in breakdowns if v is not None)),median_seconds=float(np.median(times)),host_reference=dict(seconds=ht,iterations=len(hh)-1,true_relative_residual=hr,history=hh) if audit else None,candidate_relative_error=rel(y,ref) if audit else None,max_repeat_candidate_error=max(errs) if audit else None,traffic=traffic)
    if audit and tol<=1e-8 and out['met'] and hr<=tol:assert rel(y,ref)<1e-5
    return y,out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backend',choices=['gpu','cpu'],default='gpu');ap.add_argument('--devices',nargs=2,default=['0','1']);ap.add_argument('--mesh',default='meshes/shellsphere_82k.npz');ap.add_argument('--partition');ap.add_argument('--case',default='cases/shellsphere_82k_RE1000.case');ap.add_argument('--checkpoint');ap.add_argument('--rtol',type=float);ap.add_argument('--maxiter',type=int);ap.add_argument('--repeat',type=int,default=1);ap.add_argument('--no-reference',action='store_true');ap.add_argument('--output',default='dd4_results');a=ap.parse_args()
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    if a.backend=='gpu' and len(set(a.devices))!=2:raise ValueError('two distinct GPU IDs required')
    cfg,X,E,mask,u,p,k,nut,inlet,cells,nodes,owner,args,it=build(a);n=len(X);m=np.load(a.mesh);tau=np.load(a.checkpoint)['tau'].copy() if a.checkpoint else np.full(n,cfg['inlet_tau']);k=k.copy();nut=nut.copy()
    tol=cfg['scalar_rtol'] if a.rtol is None else a.rtol;cap=cfg['scalar_maxiter'] if a.maxiter is None else a.maxiter
    assert 0<tol<1 and cap>0 and a.repeat>0 and cfg['optimized_quadrature'] is True and cfg['bf3']
    from mesh_input import boundary
    from wall_distance import evaluate
    f,ow,opp=boundary(E);wf=np.sort(m['wall_faces'],axis=1);keys=lambda z:np.ascontiguousarray(np.sort(z,axis=1),dtype=np.int32).view(np.dtype([('a','i4'),('b','i4'),('c','i4')])).ravel();idx=np.searchsorted(keys(f),keys(wf));assert np.array_equal(f[idx],wf);wk=4*ow[idx]+opp[idx]
    wall=np.zeros(n,bool);wall[wf.ravel()]=True;area=np.linalg.norm(np.cross(X[wf[:,1]]-X[wf[:,0]],X[wf[:,2]]-X[wf[:,0]]),axis=1)/2;wden=np.bincount(wf.ravel(),weights=np.repeat(area/3,3),minlength=n)
    dist,off,di=evaluate(X,E,wf,mask,light=True,packed=True,threads=cfg.get('wall_threads',16));geom=(X,E,mask,dist,off,cfg);local=[]
    for c,v in zip(cells,nodes):
        # Retain the exact global nearest-wall distance at every original quadrature point.
        d=np.concatenate([dist[off[j]:off[j+1]] for j in c]);o=np.r_[0,np.cumsum(np.diff(off)[c],dtype=np.int32)].astype(np.int32);local.append((X[v],np.searchsorted(v,E[c]).astype(np.int32),mask[c],d,o,cfg))
    ctx=mp.get_context('spawn');ranks=[Rank(ctx,a.backend,d) for d in a.devices];report=dict(backend=a.backend,checkpoint_iteration=it,cells=len(E),nodes=n,scalar_rtol=tol,scalar_maxiter=cap,coordinator='host global scalar CSR setup, wall BC, field acceptance and projection sum; resident local BiCGStab',distance=di,reference=not a.no_reference)
    def payload(mode):return [(mode,u[v],k[v],tau[v],nut[v]) for v in nodes]
    def reference(mode):
        ranks[0].send('reference',(geom,mode,u,k,tau,nut));return ranks[0].recv()
    try:
        both(ranks,'init',local);res=both(ranks,'wall',payload(-1));states={}
        for c,(keys_,ws,_,_) in zip(cells,res):
            for j,w in zip(keys_,ws):states[int(4*c[j//4]+j%4)]=w
        w=np.array([states[int(j)] for j in wk]);report['wall_setup']=[dict(device=d,tracked_peak_bytes=r[2],seconds=r[3]) for d,r in zip(a.devices,res)]
        if not a.no_reference:
            keys_,ws,_,_=reference(-1);err=rel(np.array([states[int(j)] for j in keys_]),ws);report['wall_state_relative_error']=err;assert err<1e-10
        num=np.bincount(wf.ravel(),weights=np.repeat(area*np.log(np.maximum(w[:,7],1e-8))/3,3),minlength=n);tau[wall]=np.exp(-num[wall]/wden[wall]);tau[inlet]=cfg['inlet_tau'];k[inlet]=cfg['inlet_k'];ur=cfg['relaxation']
        for mode,name,fix,old in [(0,'k',inlet,k),(1,'tau',inlet|wall,tau)]:
            res=both(ranks,'scalar',payload(mode));A=None;b=np.zeros(n)
            for v,(M,f_,_,_) in zip(nodes,res):
                mm=globalize(M,v,v,(n,n));A=mm if A is None else A+mm;b[v]+=f_
            A=A.tocsr();A.sort_indices();free=np.flatnonzero(~fix);bc=np.zeros(n);bc[fix]=old[fix];Ar=A[free][:,free].tocsr();br=(b-A@bc)[free];Ar.eliminate_zeros();Ar.sort_indices()
            audit={}
            if not a.no_reference:
                M,f_,_,_=reference(mode);audit=dict(matrix=rel(A,M),rhs=rel(b,f_),reduced_matrix=rel(Ar,M[free][:,free].tocsr()),reduced_rhs=rel(br,(f_-M@bc)[free]));assert max(audit.values())<1e-10,audit
            y,info=distributed(ranks,Ar,br,old[free],owner[free],tol,cap,a.repeat)
            if not a.no_reference:
                ranks[0].send('single_bic',(Ar,br,old[free],tol,cap));sy,si,sr,ss,sp=ranks[0].recv();info['single_device_native_reference']=dict(iterations=si,true_relative_residual=sr,seconds_including_setup=ss,tracked_peak_bytes=sp,candidate_relative_error=rel(y,sy))
            candidate=bc.copy();candidate[free]=y;negative=int(np.sum(candidate<(1e-12 if mode==0 else 1e-8)))
            if mode==0:candidate=np.maximum(candidate,1e-12);limited=0
            else:
                lo=np.maximum(1e-8,old/2);hi=np.minimum(1e4,old*2);limited=int(np.sum((candidate[free]<lo[free])|(candidate[free]>hi[free])));candidate=np.clip(candidate,lo,hi);candidate[fix]=bc[fix]
            change=rel(candidate,old);old+=ur*(candidate-old);assert np.array_equal(old[fix],bc[fix]);info.update(assembly_errors=audit,assembly=[dict(device=d,tracked_peak_bytes=r[2],seconds=r[3]) for d,r in zip(a.devices,res)],negative_candidates=negative,limited=limited,relative_candidate_change=change,fixed_bc_max_change=0.);report[name]=info;print('DD4',name,json.dumps(info),flush=True)
        res=both(ranks,'project',payload(2));num=np.zeros(n);den=np.zeros(n)
        for v,(nn,dd,_,_) in zip(nodes,res):num[v]+=nn;den[v]+=dd
        assert np.all(den>0);projected=num/den;assert np.isfinite(projected).all() and np.all(projected>=0)
        info=dict(assembly=[dict(device=d,tracked_peak_bytes=r[2],seconds=r[3]) for d,r in zip(a.devices,res)],shared_nodes=len(np.intersect1d(*nodes)),min_denominator=float(den.min()),min_nut=float(projected.min()),max_nut=float(projected.max()))
        if not a.no_reference:
            nn,dd,_,_=reference(2);info.update(numerator_relative_error=rel(num,nn),denominator_relative_error=rel(den,dd),nut_relative_error=rel(projected,nn/dd));assert max(info[q] for q in ('numerator_relative_error','denominator_relative_error','nut_relative_error'))<1e-10
        nut+=ur*(projected-nut);report['nut_projection']=info;report['met']=report['k']['met'] and report['tau']['met'];print('DD4 nut',info,flush=True)
        out=pathlib.Path(a.output)/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False);np.savez(out/'scalar_correction.npz',X=X,E=E,u=u,p=p,k=k,tau=tau,nut=nut,node_owner=owner,it=it);(out/'report.json').write_text(json.dumps(report,indent=2));print('DD4 report',out,'met',report['met'],flush=True);return 0 if report['met'] else 3
    finally:
        for r in ranks:r.close()
if __name__=='__main__':sys.exit(main())
