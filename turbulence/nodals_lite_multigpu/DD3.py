"""DD3: frozen FEM and Schur setup on host; two resident FP64 Krylov sessions.
Only halo/overlap arrays and reduction scalars are routed during iterations.
Full vectors are used for independent audits and final output, outside iteration timing.
"""
import argparse, os, sys, time, pathlib, json, multiprocessing as mp, traceback
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu
ROOT=pathlib.Path(__file__).resolve().parent

def worker(conn, backend, device):
    # Set before loading CUDA runtime through ctypes. Each process sees a single GPU.
    os.environ['CUDA_VISIBLE_DEVICES']=str(device) if backend=='gpu' else ''
    try:
        import ctypes as ct
        from native import Native, ElementParams
        from run_pipe import Desc,desc,ptr,P,arr
        lib=ct.CDLL(str(ROOT/'build/libdd2.so'));msg=ct.create_string_buffer(1024)
        lib.dd2_create.argtypes=[Desc,Desc,ct.c_int,P,ct.c_int,P,P,ct.c_int];lib.dd2_create.restype=P
        lib.dd2_op.argtypes=[P,ct.c_int,P,P,ct.c_double,ct.c_double,P,ct.c_int];lib.dd2_op.restype=ct.c_int
        lib.dd2_bytes.argtypes=[P];lib.dd2_bytes.restype=ct.c_double
        lib.dd2_destroy.argtypes=[P];lib.dd2_destroy.restype=None
        momlib=ct.CDLL(str(ROOT/'build/libdd3.so'))
        assert momlib.dd3_is_cuda()==(backend=='gpu')
        momlib.dd3_create.argtypes=[Desc,ct.c_int,P,P,ct.c_int,P,P,P,P,ct.c_int];momlib.dd3_create.restype=P
        momlib.dd3_op.argtypes=[P,ct.c_int,P,P,ct.c_double,P,ct.c_int];momlib.dd3_op.restype=ct.c_int
        momlib.dd3_bytes.restype=ct.c_double;momlib.dd3_destroy.argtypes=[P];momlib.dd3_destroy.restype=None
        mom=None;obj=None
        while True:
            cmd,data=conn.recv();t=time.perf_counter()
            if cmd=='stop':
                if mom:momlib.dd3_destroy(mom)
                if obj:lib.dd2_destroy(obj)
                conn.send(('ok',None));break
            if cmd=='assemble':
                X,E,mask,u,k,nut,cfg=data
                # Momentum assembly does not consume wall distance. Wall law uses physical owner-face geometry.
                nat=Native(X,E,mask,ElementParams(cfg['nu'],cfg['graddiv'],cfg['supg'],cfg['pspg'],int(cfg['bf3'])),backend,np.zeros((len(E),27)),True,persistent=False,compact=False,fast_interior=2,compact_walls=True,host_lean=True,host_threads=0)
                mats,rhs,ws=nat.flow(np.ascontiguousarray(u.T).ravel(),nut,k)
                result=(mats,rhs,ws,nat.wall_keys,nat.peak,time.perf_counter()-t)
                del nat
            elif cmd=='mom_setup':
                A,off,ids,send,d,b=data;keep=[];off=arr(off,np.int32);ids=arr(ids,np.int32);send=arr(send,np.int32);d=arr(d);b=arr(b)
                mom=momlib.dd3_create(desc(A,keep),len(off)-1,ptr(off),ptr(ids),len(send),ptr(send),ptr(d),ptr(b),msg,1024)
                if not mom:raise RuntimeError(msg.value.decode())
                mn=A.shape[0];mh=A.shape[1]-mn;ms=len(send)
                result=dict(device=device,owned_rows=mn,halo_columns=mh,nnz=A.nnz,colors=len(off)-1,tracked_bytes=momlib.dd3_bytes(),setup_seconds=time.perf_counter()-t)
            elif cmd=='mom_op':
                mode,a,damp=data;a=arr(a);assert len(a)==[mn,mh,mh,0][mode];z=np.empty([ms,ms,1,mn][mode]);rc=momlib.dd3_op(mom,mode,ptr(a),ptr(z),damp,msg,1024)
                if rc:raise RuntimeError(msg.value.decode())
                result=z
            elif cmd=='mom_release':
                momlib.dd3_destroy(mom);mom=None;result=None
            elif cmd=='setup':
                A,L,iq,ir=data;keep=[];iq=np.ascontiguousarray(iq,dtype=np.int32);ir=np.ascontiguousarray(ir,dtype=np.int32)
                obj=lib.dd2_create(desc(A,keep),desc(L,keep),len(iq),ptr(iq),len(ir),ptr(ir),msg,1024)
                if not obj:raise RuntimeError(msg.value.decode())
                n=A.shape[0];h=A.shape[1]-n;o=L.shape[0]-n;ne=len(iq);oe=len(ir)
                sizes=[1,oe+1,o,1,ne,1,1,ne,1,n,n,n+o,n,n];ins=[n,0,o,oe,0,h,0,0,h,0,n+h,n+o,0,0]
                result={'rows':n,'columns':A.shape[1],'nnz':A.nnz,'overlap_rows':L.shape[0],'overlap_nnz':L.nnz,'tracked_bytes':lib.dd2_bytes(obj),'setup_seconds':time.perf_counter()-t}
            elif cmd=='op':
                mode,a,c=data;a=arr(a);assert len(a)==ins[mode],(mode,len(a),ins[mode]);z=np.empty(sizes[mode]);rc=lib.dd2_op(obj,mode,ptr(a),ptr(z),c,0.,msg,1024)
                if rc:raise RuntimeError(msg.value.decode())
                result=z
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
        except (EOFError,BrokenPipeError,OSError):pass
        finally:
            self.conn.close();self.proc.join(timeout=5)
            if self.proc.is_alive():self.proc.terminate();self.proc.join()

def both(ranks,cmd,args):
    for rank,data in zip(ranks,args):rank.send(cmd,data)
    return [rank.recv() for rank in ranks]

def rel(a,b):
    if hasattr(a,'data') and isinstance(a,csr_matrix):return float(np.linalg.norm((a-b).data)/max(np.linalg.norm(b.data),1e-300))
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))

def globalize(A,rows,cols,shape):
    a=A.tocoo();return coo_matrix((a.data,(rows[a.row],cols[a.col])),shape=shape).tocsr()

def build(a):
    from mesh_input import boundary
    cfg=json.loads(pathlib.Path(a.case).read_text());m=np.load(a.mesh);X=np.ascontiguousarray(m['X'],dtype=np.float64);E=np.ascontiguousarray(m['E'],dtype=np.int32).copy();n=len(X);ne=len(E)
    neg=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1))<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    f,owner,opp=boundary(E);keys=lambda z:np.ascontiguousarray(np.sort(z,axis=1),dtype=np.int32).view(np.dtype([('a','i4'),('b','i4'),('c','i4')])).ravel()
    widx=np.searchsorted(keys(f),keys(m['wall_faces']));assert np.array_equal(keys(f)[widx],keys(m['wall_faces']));mask=np.zeros(ne,np.int32);np.bitwise_or.at(mask,owner[widx],1<<opp[widx]);inlet=np.zeros(n,bool);inlet[m['inlet_faces'].ravel()]=True
    if a.checkpoint:
        cp=np.load(a.checkpoint);assert np.array_equal(cp['X'],X) and np.array_equal(cp['E'],E),'checkpoint mesh/order differs';u=cp['u'];p=cp['p'];k=cp['k'];nut=cp['nut'];iteration=int(cp['it'])
    else:
        u=m['initial_velocity'].copy();p=np.zeros(n);k=np.full(n,cfg['inlet_k']);nut=np.full(n,cfg['inlet_k']*cfg['inlet_tau']);iteration=0
        if 'inlet_direction' in m:u[inlet]=cfg['inlet_speed']*m['inlet_direction']
    if a.partition:
        z=np.load(a.partition);part=z['cell_partition'];assert len(part)==ne and set(np.unique(part))=={0,1}
    else:
        order=np.argsort(X[E].mean(1)[:,1],kind='stable');part=np.ones(ne,np.int32);part[order[:ne//2]]=0
    assert all(np.all(np.isfinite(v)) for v in (u,p,k,nut))
    cells=[np.flatnonzero(part==i) for i in (0,1)];nodes=[np.unique(E[c]) for c in cells];ownership=np.ones(n,np.int32);ownership[nodes[0]]=0
    assert np.array_equal(np.unique(np.concatenate(nodes)),np.arange(n))
    print('DD3 mesh',ne,n,'checkpoint iteration',iteration,'owned cells',list(map(len,cells)),'shared nodes',len(np.intersect1d(*nodes)),flush=True)
    args=[]
    for c,v in zip(cells,nodes):
        e=np.searchsorted(v,E[c]).astype(np.int32);args.append((X[v],e,mask[c],u[v],k[v],nut[v],cfg))
    return cfg,X,E,mask,u,p,k,nut,inlet,cells,nodes,ownership,args,iteration

def pcg(mv,pc,b,tol,cap):
    x=np.zeros_like(b);r=b.copy();bn=np.linalg.norm(b);history=[1. if bn else 0.];rho0=0.;q=None
    for i in range(cap):
        if history[-1]<=tol:break
        z=pc(r);rho=float(r@z)
        if not np.isfinite(rho) or rho<=0:raise RuntimeError('Schwarz PCG nonpositive rho')
        q=z if q is None else z+(rho/rho0)*q;v=mv(q);den=float(q@v)
        if not np.isfinite(den) or den<=0:raise RuntimeError('Schur PCG nonpositive curvature')
        alpha=rho/den;x+=alpha*q;r-=alpha*v;rho0=rho;history.append(float(np.linalg.norm(r)/bn))
    true=float(np.linalg.norm(b-mv(x))/max(bn,1e-300));return x,history,true

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backend',choices=['gpu','cpu'],default='gpu');ap.add_argument('--devices',nargs=2,default=['0','1']);ap.add_argument('--mesh',default='meshes/shellsphere_82k.npz');ap.add_argument('--partition',default=None);ap.add_argument('--case',default='cases/shellsphere_82k_RE1000.case');ap.add_argument('--checkpoint');ap.add_argument('--rtol',type=float,default=.1);ap.add_argument('--maxiter',type=int,default=100);ap.add_argument('--overlap',type=int,default=1);ap.add_argument('--no-reference',action='store_true');ap.add_argument('--output',default='dd3_results');ap.add_argument('--repeat',type=int,default=1);ap.add_argument('--compare',action='store_true');ap.add_argument('--momentum-repeat',type=int,default=1);a=ap.parse_args()
    if a.momentum_repeat<1 or a.repeat<1 or a.overlap<0 or a.maxiter<1 or not 0<a.rtol<1:raise ValueError('invalid iteration settings')
    if a.backend=='gpu' and len(set(a.devices))!=2:raise ValueError('specify two distinct GPU IDs')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    cfg,X,E,mask,u,p,k,nut,inlet,cells,nodes,owner,args,it=build(a);n=len(X);ctx=mp.get_context('spawn');ranks=[Rank(ctx,a.backend,d) for d in a.devices];report={'backend':a.backend,'checkpoint_iteration':it,'cells':len(E),'nodes':n,'overlap':a.overlap,'local_pc':'PMIS FP32 L1-Jacobi V-cycle' if a.backend=='gpu' else 'CPU overlap diagonal (test only)','coordinator':'host global CSR and final SIMPLE correction; resident local momentum sweeps and pressure Krylov; host halo and scalar routing'}
    try:
        local=both(ranks,'assemble',args);print('DD3 local assembly seconds and peak bytes',[(v[-1],v[-2]) for v in local],flush=True)
        report['assembly']=[dict(device=d,cells=len(c),nodes=len(v),seconds=l[-1],peak_tracked_bytes=l[-2]) for d,c,v,l in zip(a.devices,cells,nodes,local)]
        mats=[None]*5;rhs=np.zeros(3*n);states={}
        for c,v,l in zip(cells,nodes,local):
            mm,rr,ws,wkeys,_,_=l;vv=np.concatenate([v+i*n for i in range(3)])
            for j,(row,col) in enumerate(((vv,vv),(np.arange(n)[v],vv),(v,vv),(vv,v),(v,v))):
                shape=(3*n if j in (0,3) else n,3*n if j in (0,1,2) else n);b=globalize(mm[j],row,col,shape);mats[j]=b if mats[j] is None else mats[j]+b
            rhs[vv]+=rr
            for key,w in zip(wkeys,ws):states[int(4*c[key//4]+key%4)]=w
        del local
        if not a.no_reference:
            # Reference allocated on rank 0 only, after both local assemblies complete. Not part of distributed memory claim.
            ranks[0].send('assemble',(X,E,mask,u,k,nut,cfg));ref,rr,ws,wk,peak,sec=ranks[0].recv();errors={name:rel(v,z) for name,v,z in zip('ABDGC',mats,ref)};errors['rhs']=rel(rhs,rr);errors['wall']=rel(np.array([states[int(key)] for key in wk]),ws);print('DD3 distributed assembly relative errors',errors,flush=True);report['assembly_errors']=errors;report['reference_peak_bytes']=peak;assert max(errors.values())<1e-10;del ref,rr,ws
        A,B,D,G,C=mats;free=np.flatnonzero(~inlet);nf=len(free);uf=np.concatenate([free+j*n for j in range(3)]);H=np.empty((nf,3,3))
        for i in range(3):
            for j in range(3):H[:,i,j]=np.asarray(A[free+i*n,free+j*n]).ravel()
        from dd3_momentum import predictor
        uold=u.T.ravel().copy();pred,report['momentum']=predictor(both,ranks,A,G,rhs,uold,p,uf,owner,cfg,a.momentum_repeat)
        H=(H+H.transpose(0,2,1))*.5
        if np.any(np.linalg.eigvalsh(H)[:,0]<=0):raise RuntimeError('non-SPD symmetric nodal blocks at this checkpoint')
        Qinv=np.linalg.inv(H);ix=np.arange(nf);qr=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,:,None],Qinv.shape);qc=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,None,:],Qinv.shape);Q=coo_matrix((Qinv.ravel(),(qr.ravel(),qc.ravel())),shape=(3*nf,3*nf)).tocsr();B=B[:,uf];S=(C+B@Q@B.T).tocsr();S=((S+S.T)*.5).tocsr();S.eliminate_zeros();S.sort_indices();b=D@pred-C@p;continuity_before=float(np.linalg.norm(D@uold-C@p));Bt=B.T.tocsr();Df=D;Cf=C;Af=A;Gf=G;Ffull=rhs.copy()
        del mats,A,B,D,G,C,H,Qinv,rhs,states
        owned=[np.flatnonzero(owner==i) for i in (0,1)];cols=[];over=[];setup=[];gh=[];go=[]
        for ids in owned:
            rows=S[ids];c=np.setdiff1d(rows.indices,ids);o=ids
            for _ in range(a.overlap):o=np.unique(np.r_[o,S[o].indices])
            o=np.setdiff1d(o,ids);gh.append(c);go.append(o);cols.append(np.r_[ids,c]);over.append(np.r_[ids,o])
        for i,ids in enumerate(owned):
            j=1-i;assert np.all(owner[gh[j]]==i) and np.all(owner[go[j]]==i)
            A=S[ids][:,cols[i]].tocsr();L=S[over[i]][:,over[i]].tocsr();A.sort_indices();L.sort_indices()
            setup.append((A,L,np.searchsorted(ids,gh[j]),np.searchsorted(ids,go[j])))
        info=both(ranks,'setup',setup);del setup
        for i,inf in enumerate(info):inf.update(device=a.devices[i],owned=len(owned[i]),halo_columns=len(gh[i]),overlap_extra=len(go[i]));print('DD3 rank',i,inf,flush=True)
        report['rank_setup']=info;report['schur_nnz']=S.nnz
        Z=np.eye(2)[owner];Sc=Z.T@(S@Z);np.linalg.cholesky(Sc);Sci=np.linalg.inv(Sc)
        report['coarse_matrix']=Sc.tolist();empty=np.empty(0)
        def op(mode,inputs=None,coeff=None):
            if inputs is None:inputs=[empty,empty]
            if coeff is None:coeff=[0.,0.]
            return both(ranks,'op',[(mode,inputs[i],float(coeff[i])) for i in (0,1)])
        def assemble_vec(v):
            out=np.empty(n)
            for i in (0,1):out[owned[i]]=v[i]
            return out
        def host_mv(x):return assemble_vec(op(10,[x[c] for c in cols]))
        def host_pc(x):
            z=Z@(Sci@(Z.T@x));v=op(11,[x[o] for o in over])
            for i in (0,1):z[over[i]]+=v[i]
            return z
        rng=np.random.default_rng(123);xx=rng.normal(size=n);yy=rng.normal(size=n);zx=host_pc(xx);zy=host_pc(yy);err=rel(host_mv(xx),S@xx);sym=abs(xx@zy-yy@zx)/max(abs(xx@zy),abs(yy@zx),1e-300)
        assert err<1e-11 and sym<1e-3 and xx@zx>0 and yy@zy>0
        report.update(spmv_relative_error=err,pc_sample_symmetry=float(sym),pc_positive_sample=float(xx@zx));print('DD3 audit',err,sym,flush=True)
        # Audit the actual resident gather, overlap accumulation and halo SpMV, not just full-vector reference.
        op(0,[xx[i] for i in owned]);r=op(1);coarse=Sci@np.array([v[-1] for v in r]);z=op(2,[r[1][:-1],r[0][:-1]],coarse);op(3,[z[1],z[0]]);zres=assemble_vec(op(12));q=op(4);op(5,[q[1],q[0]]);ares=assemble_vec(op(13));e1=rel(zres,zx);e2=rel(ares,S@zres);report.update(resident_schwarz_relative_error=e1,resident_spmv_relative_error=e2);print('DD3 resident operator audit',e1,e2,flush=True);assert e1<1e-5 and e2<1e-10
        if a.compare:
            t=time.perf_counter();ref,hh,rr=pcg(host_mv,host_pc,b,a.rtol,a.maxiter);report['host_vector_reference']={'seconds':time.perf_counter()-t,'history':hh,'true_relative_residual':rr,'iterations':len(hh)-1}
        def resident():
            t=time.perf_counter();bn2=sum(v[0] for v in op(0,[b[i] for i in owned]));h=[1. if bn2 else 0.];rho0=0.;niter=0;scalar=16;logical=0
            for it in range(a.maxiter):
                if h[-1]<=a.rtol:break
                r=op(1);coarse=Sci@np.array([v[-1] for v in r]);z=op(2,[r[1][:-1],r[0][:-1]],coarse);rho=sum(v[0] for v in op(3,[z[1],z[0]]));
                if not np.isfinite(rho) or rho<=0:raise RuntimeError('DD3 nonpositive rho')
                q=op(4,coeff=[rho/rho0 if it else 0.]*2);den=sum(v[0] for v in op(5,[q[1],q[0]]));
                if not np.isfinite(den) or den<=0:raise RuntimeError('DD3 nonpositive curvature')
                rn2=sum(v[0] for v in op(6,coeff=[rho/den]*2));rho0=rho;h.append(float(np.sqrt(rn2/bn2)));niter+=1;scalar+=8*2*7;logical+=8*(2*sum(map(len,go))+sum(map(len,gh)))
            q=op(7);true2=sum(v[0] for v in op(8,[q[1],q[0]]));elapsed=time.perf_counter()-t;logical+=8*sum(map(len,gh));scalar+=16
            delta=assemble_vec(op(9));true=float(np.sqrt(true2/max(bn2,1e-300)));return delta,h,true,elapsed,dict(halo_and_overlap_logical_bytes=logical,halo_and_overlap_device_host_bytes=2*logical,scalar_payload_bytes_estimate=scalar,rhs_upload_bytes=8*n,final_solution_download_bytes=8*n,full_vector_transfers_inside_iterations=0)
        times=[];residuals=[];iterations=[]
        for repeat in range(a.repeat):
            delta,h,true,sec,traffic=resident();times.append(sec);residuals.append(true);iterations.append(len(h)-1)
        independent=float(np.linalg.norm(b-S@delta)/max(np.linalg.norm(b),1e-300));assert abs(independent-true)<1e-10
        report.update(pcg_iterations=len(h)-1,pcg_history=h,true_relative_residual=true,independent_relative_residual=independent,solve_seconds=times[-1],repeat=a.repeat,median_solve_seconds=float(np.median(times)),met=max(residuals)<=a.rtol,repeat_true_residual_range=[min(residuals),max(residuals)],repeat_iteration_range=[min(iterations),max(iterations)],traffic=traffic)
        if a.compare:
            report['resident_vs_host_correction_relative']=rel(delta,ref);report['history_max_abs_diff']=float(np.max(np.abs(np.array(h)-hh))) if len(h)==len(hh) else None
            if a.backend=='cpu' and a.rtol<=1e-8:assert rel(delta,ref)<1e-8
            print('DD3 comparison',report['resident_vs_host_correction_relative'], 'host iterations',len(hh)-1,flush=True)
        # One frozen SIMPLE correction, same symmetric Q as in the original solver.
        # Host only at this stage; do not treat this as a resident distributed correction.
        alpha=float(cfg['pressure_relaxation']);uc=pred.copy();uc[uf]-=alpha*(Q@(Bt@delta));pc=p+alpha*delta
        report['frozen_simple']={'continuity_before':continuity_before,'continuity_predictor':float(np.linalg.norm(b)),'continuity_corrected':float(np.linalg.norm(Df@uc-Cf@pc)),'momentum_before':float(np.linalg.norm((Ffull-Af@uold-Gf@p)[uf])),'momentum_predictor':float(np.linalg.norm((Ffull-Af@pred-Gf@p)[uf])),'momentum_corrected':float(np.linalg.norm((Ffull-Af@uc-Gf@pc)[uf])),'inlet_max_change':float(np.max(np.abs(uc[np.setdiff1d(np.arange(3*n),uf)]-uold[np.setdiff1d(np.arange(3*n),uf)]),initial=0.)),'pressure_relaxation':alpha,'correction_backend':'host reference'}
        assert np.isfinite(uc).all() and np.isfinite(pc).all() and report['frozen_simple']['inlet_max_change']==0
        print('DD3 frozen SIMPLE',report['frozen_simple'],flush=True)
        print('DD3 PCG',report['pcg_iterations'],'true residual',true,'independent',independent,'met',report['met'],'median seconds',report['median_solve_seconds'],'traffic',traffic,flush=True)
        out=pathlib.Path(a.output)/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False);np.savez(out/'pressure_correction.npz',delta_p=delta,continuity_rhs=b,node_owner=owner,u_predictor=pred.reshape(3,n).T,u_corrected=uc.reshape(3,n).T,p_corrected=pc);(out/'report.json').write_text(json.dumps(report,indent=2));print('DD3 report',out,flush=True);return 0 if report['met'] else 3
    finally:
        for r in ranks:r.close()
if __name__=='__main__':sys.exit(main())
