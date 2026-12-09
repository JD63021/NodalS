import os,time,traceback
import numpy as np
from DD3 import ROOT,both,rel
from DD4 import projection_raw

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
        momlib.dd3_create_block.argtypes=momlib.dd3_create.argtypes;momlib.dd3_create_block.restype=P
        momlib.dd3_op.argtypes=[P,ct.c_int,P,P,ct.c_double,P,ct.c_int];momlib.dd3_op.restype=ct.c_int
        momlib.dd3_bytes.restype=ct.c_double;momlib.dd3_destroy.argtypes=[P];momlib.dd3_destroy.restype=None
        mom=None;obj=None
        slib=ct.CDLL(str(ROOT/'build/libdd4.so'));msg=ct.create_string_buffer(1024)
        slib.dd4_is_cuda.restype=ct.c_int;assert slib.dd4_is_cuda()==(backend=='gpu')
        slib.dd4_create.argtypes=[Desc,ct.c_int,P,P,P,P,ct.c_int];slib.dd4_create.restype=P
        slib.dd4_op.argtypes=[P,ct.c_int,P,P,ct.c_double,ct.c_double,P,ct.c_int];slib.dd4_op.restype=ct.c_int
        slib.dd4_bytes.restype=ct.c_double;slib.dd4_destroy.argtypes=[P];slib.dd4_destroy.restype=None
        nat=None;sobj=None
        def make(data):
            X,E,mask,dist,off,cfg=data
            return Native(X,E,mask,ElementParams(cfg['nu'],cfg['graddiv'],cfg['supg'],cfg['pspg'],int(cfg['bf3'])),backend,dist,True,persistent=False,compact=False,fast_interior=2,compact_walls=True,dist_offsets=off,host_lean=True,host_threads=0)

        while True:
            cmd,data=conn.recv();t=time.perf_counter()
            if cmd=='stop':
                if sobj:slib.dd4_destroy(sobj)
                if mom:momlib.dd3_destroy(mom)
                if obj:lib.dd2_destroy(obj)
                conn.send(('ok',None));break
            if cmd=='init':nat=make(data);result=None
            elif cmd=='flow':
                u,k,nut=data;nat.peak=0;nat.cycle_peak=0
                mats,rhs,ws=nat.flow(np.ascontiguousarray(u.T).ravel(),nut,k)
                result=(mats,rhs,ws,nat.wall_keys,float(nat.peak),time.perf_counter()-t)
            elif cmd=='nodal_inverse':
                from nodal_blocks import native_inverse
                inv,stats=native_inverse(nat.sol,data);result=(inv[0],inv[1],stats.tolist())
            elif cmd=='pressure_release':
                if obj:lib.dd2_destroy(obj);obj=None
                result=None
            elif cmd in ('mom_setup','mom_block_setup'):
                A,off,ids,send,d,b=data;keep=[];off=arr(off,np.int32);ids=arr(ids,np.int32);send=arr(send,np.int32);d=arr(d);b=arr(b)
                create=momlib.dd3_create_block if cmd=="mom_block_setup" else momlib.dd3_create
                mom=create(desc(A,keep),len(off)-1,ptr(off),ptr(ids),len(send),ptr(send),ptr(d),ptr(b),msg,1024)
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
            elif cmd in ('wall','scalar','project','reference'):
                if cmd=='reference':
                    geom,mode,u,k,tau,nut=data;use=make(geom)
                else:
                    mode,u,k,tau,nut=data;use=nat
                uv=np.ascontiguousarray(u.T).ravel()
                if mode==-1:
                    _,_,ws=use.flow(uv,nut,k);result=(use.wall_keys,ws,float(use.peak),time.perf_counter()-t)
                elif mode==2:
                    num,den,peak=projection_raw(use,uv,k,tau);result=(num,den,peak,time.perf_counter()-t)
                else:
                    M,f=use.scalar(uv,k,tau,mode);result=(M,f,float(max(use.phase_peak.get("scalar_assembly",0),use.phase_peak.get("static_scalar_setup",0))),time.perf_counter()-t)
                if cmd=='reference':del use
            elif cmd=='single_bic':
                A,b,x,tol,cap=data;y,it,rr=nat.bic(A,b,x,tol,cap);result=(y,it,rr,time.perf_counter()-t,float(nat.phase_peak.get('scalar_solve',0)))
            elif cmd=='scalar_setup':
                A,send,d,b=data;keep=[];send=arr(send,np.int32);d=arr(d);b=arr(b)
                if sobj:slib.dd4_destroy(sobj);sobj=None
                sobj=slib.dd4_create(desc(A,keep),len(send),ptr(send),ptr(d),ptr(b),msg,1024)
                if not sobj:raise RuntimeError(msg.value.decode())
                n=A.shape[0];h=A.shape[1]-n;ns=len(send)
                result=dict(device=device,owned_rows=n,halo_columns=h,nnz=A.nnz,tracked_bytes=slib.dd4_bytes(),setup_seconds=time.perf_counter()-t)
            elif cmd=='scalar_op':
                mode,x,a,c=data;x=arr(x);ins=[n,h,0,0,h,0,0,h,0,0,h,0];outs=[ns,1,1,ns,1,1,ns,2,1,ns,1,n]
                assert len(x)==ins[mode],(mode,len(x),ins[mode]);z=np.empty(outs[mode]);rc=slib.dd4_op(sobj,mode,ptr(x),ptr(z),a,c,msg,1024)
                if rc:raise RuntimeError(msg.value.decode())
                result=z
            elif cmd=='scalar_release':slib.dd4_destroy(sobj);sobj=None;result=None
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


def pressure(ranks,S,b,owner,a):
    n=len(owner);report={}
    try:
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
        for i,inf in enumerate(info):inf.update(device=a.devices[i],owned=len(owned[i]),halo_columns=len(gh[i]),overlap_extra=len(go[i]));pass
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
        delta,h,true,sec,traffic=resident()
        independent=float(np.linalg.norm(b-S@delta)/max(np.linalg.norm(b),1e-300))
        if abs(independent-true)>1e-8*max(1.,true):raise RuntimeError('pressure residual audit failed')
        report.update(pcg_iterations=len(h)-1,true_relative_residual=true,independent_relative_residual=independent,solve_seconds=sec,traffic=traffic)
        return delta,report
    finally:
        both(ranks,'pressure_release',[None,None])
