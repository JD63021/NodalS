"""Two real device processes, frozen DD0 BF3 FEM assembly and distributed Schur-PCG.
Coordinator intentionally gathers numerical CSR on HOST for this verification milestone.
No replicated global matrix on either device in the distributed solve.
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
        lib=ct.CDLL(str(ROOT/'build/libdd1.so'));msg=ct.create_string_buffer(1024)
        lib.dd1_create.argtypes=[Desc,Desc,P,ct.c_int];lib.dd1_create.restype=P
        for name in ('dd1_mv','dd1_pc'):
            f=getattr(lib,name);f.argtypes=[P,P,P,P,ct.c_int];f.restype=ct.c_int
        lib.dd1_bytes.argtypes=[P];lib.dd1_bytes.restype=ct.c_double
        lib.dd1_destroy.argtypes=[P];lib.dd1_destroy.restype=None
        obj=None;factor=None
        while True:
            cmd,data=conn.recv();t=time.perf_counter()
            if cmd=='stop':
                if obj:lib.dd1_destroy(obj)
                conn.send(('ok',None));break
            if cmd=='assemble':
                X,E,mask,u,k,nut,cfg=data
                # Momentum assembly does not consume wall distance. Wall law uses physical owner-face geometry.
                nat=Native(X,E,mask,ElementParams(cfg['nu'],cfg['graddiv'],cfg['supg'],cfg['pspg'],int(cfg['bf3'])),backend,np.zeros((len(E),27)),True,persistent=False,compact=False,fast_interior=2,compact_walls=True,host_lean=True,host_threads=0)
                mats,rhs,ws=nat.flow(np.ascontiguousarray(u.T).ravel(),nut,k)
                result=(mats,rhs,ws,nat.wall_keys,nat.peak,time.perf_counter()-t)
                del nat
            elif cmd=='setup':
                A,L=data;keep=[];obj=lib.dd1_create(desc(A,keep),desc(L,keep),msg,1024)
                if not obj:raise RuntimeError(msg.value.decode())
                nr=A.shape[0];nl=L.shape[0]
                if backend=='cpu':factor=splu(L.tocsc())
                result={'rows':nr,'columns':A.shape[1],'nnz':A.nnz,'overlap_rows':nl,'overlap_nnz':L.nnz,'tracked_bytes':lib.dd1_bytes(obj),'setup_seconds':time.perf_counter()-t}
            elif cmd in ('mv','pc'):
                a=arr(data);z=np.empty(nr if cmd=='mv' else nl)
                if cmd=='pc' and backend=='cpu':z=factor.solve(a)
                else:
                    rc=getattr(lib,'dd1_'+cmd)(obj,ptr(a),ptr(z),msg,1024)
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
    print('DD1 mesh',ne,n,'checkpoint iteration',iteration,'owned cells',list(map(len,cells)),'shared nodes',len(np.intersect1d(*nodes)),flush=True)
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
    ap=argparse.ArgumentParser();ap.add_argument('--backend',choices=['gpu','cpu'],default='gpu');ap.add_argument('--devices',nargs=2,default=['0','1']);ap.add_argument('--mesh',default='meshes/shellsphere_82k.npz');ap.add_argument('--partition',default=None);ap.add_argument('--case',default='cases/shellsphere_82k_RE1000.case');ap.add_argument('--checkpoint');ap.add_argument('--rtol',type=float,default=.1);ap.add_argument('--maxiter',type=int,default=100);ap.add_argument('--overlap',type=int,default=1);ap.add_argument('--no-reference',action='store_true');ap.add_argument('--output',default='dd1_results');a=ap.parse_args()
    if a.overlap<0 or a.maxiter<1 or not 0<a.rtol<1:raise ValueError('invalid iteration settings')
    if a.backend=='gpu' and len(set(a.devices))!=2:raise ValueError('specify two distinct GPU IDs')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    cfg,X,E,mask,u,p,k,nut,inlet,cells,nodes,owner,args,it=build(a);n=len(X);ctx=mp.get_context('spawn');ranks=[Rank(ctx,a.backend,d) for d in a.devices];report={'backend':a.backend,'checkpoint_iteration':it,'cells':len(E),'nodes':n,'overlap':a.overlap,'local_pc':'PMIS FP32 L1-Jacobi V-cycle' if a.backend=='gpu' else 'CPU sparse LU (test only)','coordinator':'host global CSR and Krylov vectors; local device CSR and AMG'}
    try:
        local=both(ranks,'assemble',args);print('DD1 local assembly seconds and peak bytes',[(v[-1],v[-2]) for v in local],flush=True)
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
            ranks[0].send('assemble',(X,E,mask,u,k,nut,cfg));ref,rr,ws,wk,peak,sec=ranks[0].recv();errors={name:rel(v,z) for name,v,z in zip('ABDGC',mats,ref)};errors['rhs']=rel(rhs,rr);errors['wall']=rel(np.array([states[int(key)] for key in wk]),ws);print('DD1 distributed assembly relative errors',errors,flush=True);report['assembly_errors']=errors;report['reference_peak_bytes']=peak;assert max(errors.values())<1e-10;del ref,rr,ws
        A,B,D,G,C=mats;free=np.flatnonzero(~inlet);nf=len(free);uf=np.concatenate([free+j*n for j in range(3)]);H=np.empty((nf,3,3))
        for i in range(3):
            for j in range(3):H[:,i,j]=np.asarray(A[free+i*n,free+j*n]).ravel()
        H=(H+H.transpose(0,2,1))*.5
        if np.any(np.linalg.eigvalsh(H)[:,0]<=0):raise RuntimeError('non-SPD symmetric nodal blocks at this checkpoint')
        Qinv=np.linalg.inv(H);ix=np.arange(nf);qr=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,:,None],Qinv.shape);qc=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,None,:],Qinv.shape);Q=coo_matrix((Qinv.ravel(),(qr.ravel(),qc.ravel())),shape=(3*nf,3*nf)).tocsr();B=B[:,uf];S=(C+B@Q@B.T).tocsr();S=((S+S.T)*.5).tocsr();S.eliminate_zeros();S.sort_indices();b=D@u.T.ravel()-C@p
        del mats,A,B,D,G,C,Q,H,Qinv,rhs,states
        owned=[np.flatnonzero(owner==i) for i in (0,1)];cols=[];over=[];setup=[]
        for ids in owned:
            rows=S[ids];c=np.unique(np.r_[ids,rows.indices]);o=ids
            for _ in range(a.overlap):o=np.unique(np.r_[o,S[o].indices])
            cols.append(c);over.append(o);setup.append((rows[:,c].tocsr(),S[o][:,o].tocsr()))
        info=both(ranks,'setup',setup);del setup
        for i,inf in enumerate(info):inf.update(device=a.devices[i],owned=len(owned[i]),halo_columns=int(len(np.setdiff1d(cols[i],owned[i]))),overlap_extra=len(over[i])-len(owned[i]));print('DD1 rank',i,inf,flush=True)
        report['rank_setup']=info;report['schur_nnz']=S.nnz;halo_count=sum(i['halo_columns'] for i in info)
        # Coarse pressure correction (two piecewise constant basis vectors). Galerkin SPD on full global S.
        Z=np.eye(2)[owner];Sc=Z.T@(S@Z);np.linalg.cholesky(Sc);counts={'mv':0,'pc':0,'mv_seconds':0.,'pc_seconds':0.,'host_stage_bytes':0,'logical_halo_bytes':0};
        def mv(x):
            t=time.perf_counter();out=np.empty(n);v=both(ranks,'mv',[x[c] for c in cols]);
            for ids,z in zip(owned,v):out[ids]=z
            counts['mv']+=1;counts['mv_seconds']+=time.perf_counter()-t;counts['host_stage_bytes']+=8*(sum(map(len,cols))+n);counts['logical_halo_bytes']+=8*halo_count;return out
        def pc(x):
            t=time.perf_counter();out=Z@np.linalg.solve(Sc,Z.T@x);v=both(ranks,'pc',[x[o] for o in over]);
            for o,z in zip(over,v):out[o]+=z
            counts['pc']+=1;counts['pc_seconds']+=time.perf_counter()-t;counts['host_stage_bytes']+=16*sum(map(len,over));return out
        rng=np.random.default_rng(123);x=rng.normal(size=n);y=rng.normal(size=n);err=rel(mv(x),S@x);zx=pc(x);zy=pc(y);sym=abs(x@zy-y@zx)/max(abs(x@zy),abs(y@zx),np.linalg.norm(x)*np.linalg.norm(zy)*1e-15);print('DD1 SpMV rel',err,'Schwarz sampled symmetry',sym,'positive quadratic',float(x@zx),flush=True);assert err<1e-11 and x@zx>0 and y@zy>0
        report.update(spmv_relative_error=err,pc_sample_symmetry=float(sym),pc_positive_sample=float(x@zx),coarse_matrix=Sc.tolist());
        if sym>1e-3:raise RuntimeError('local preconditioner symmetry audit failed; do not use PCG')
        counts={key:0. if key.endswith('seconds') else 0 for key in counts};t=time.perf_counter();delta,h,true=pcg(mv,pc,b,a.rtol,a.maxiter);report.update(pcg_iterations=len(h)-1,pcg_history=h,true_relative_residual=true,independent_relative_residual=float(np.linalg.norm(b-S@delta)/max(np.linalg.norm(b),1e-300)),solve_seconds=time.perf_counter()-t,met=true<=a.rtol,traffic=counts);print('DD1 PCG',report['pcg_iterations'],'true residual',true,'independent',report['independent_relative_residual'],'met',report['met'],flush=True)
        out=pathlib.Path(a.output)/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False);np.savez(out/'pressure_correction.npz',delta_p=delta,continuity_rhs=b,node_owner=owner);(out/'report.json').write_text(json.dumps(report,indent=2));print('DD1 report',out,flush=True);return 0 if report['met'] else 3
    finally:
        for r in ranks:r.close()
if __name__=='__main__':sys.exit(main())
