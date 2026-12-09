"""DD5: evolving two-rank SST RANS. Global host CSR is an intentional interim design."""
import argparse, json, pathlib, time, multiprocessing as mp, os, sys
from types import SimpleNamespace
import numpy as np
from scipy.sparse import coo_matrix
from DD3 import build, globalize, both, rel
from DD4 import distributed
from dd5_workers import Rank, pressure
from dd3_momentum import predictor
from mesh_input import boundary
from wall_distance import evaluate
from run_general import facegeo
from vtu_output import write_vtu

class ScalarRank:
    def __init__(self,rank):self.rank=rank
    def send(self,cmd,data):self.rank.send('scalar_'+cmd if cmd in ('setup','op','release') else cmd,data)
    def recv(self):return self.rank.recv()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('case',nargs='?',default='cases/shellsphere_dd5.case');ap.add_argument('--backend',choices=['cpu','gpu']);ap.add_argument('--devices',nargs=2,default=['0','1']);ap.add_argument('--checkpoint');ap.add_argument('--partition');ap.add_argument('--mesh');ap.add_argument('--iterations',type=int);ap.add_argument('--output');ap.add_argument('--audit-first',action='store_true');a=ap.parse_args()
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    cfg=json.loads(pathlib.Path(a.case).read_text());a.mesh=a.mesh or cfg['mesh'];a.partition=a.partition or cfg.get('partition');a.backend=a.backend or cfg['backend'];a.rtol=cfg['pressure_rtol'];a.maxiter=cfg['pressure_maxiter'];a.overlap=cfg.get('dd_overlap',1)
    if a.backend=='gpu' and len(set(a.devices))!=2:raise ValueError('two different GPU IDs required')
    if not(cfg['bf3'] and cfg['optimized_quadrature'] is True and cfg['momentum_mode']=='segregated' and cfg['simple_maxiter']==1 and cfg['schur_approximation']=='block_A' and cfg['fast_interior']==2):raise ValueError('DD5 supports the validated BF3 single-cycle segregated block_A formulation only')
    steps=a.iterations if a.iterations is not None else cfg['outer_maxiter'];assert steps>0 and a.overlap>=0
    cfg.update(backend=a.backend,mesh=a.mesh,partition=a.partition,outer_maxiter=steps,dd_amg_policy='rebuild_every_cycle_l1jacobi',dd_coordinator='global host CSR; device-local linear iterations',devices=a.devices)
    # build() reads the original case; overrides here affect orchestration, not the physical parameters.
    _,X,E,mask,u,p,k,nut,inlet,cells,nodes,owner,_,it0=build(a);n=len(X);ne=len(E);m=np.load(a.mesh)
    u=u.copy();p=p.copy();k=k.copy();nut=nut.copy();tau=np.load(a.checkpoint)['tau'].copy() if a.checkpoint else np.full(n,cfg['inlet_tau'])
    if a.checkpoint:assert np.allclose(u[inlet],cfg['inlet_speed']*m['inlet_direction'] if 'inlet_speed' in cfg else m['inlet_velocity'][inlet],rtol=1e-12,atol=1e-14)
    else:
        u[inlet]=cfg['inlet_speed']*m['inlet_direction'] if 'inlet_speed' in cfg else m['inlet_velocity'][inlet]
    f,ow,opp=boundary(E);keys=lambda z:np.ascontiguousarray(np.sort(z,axis=1),dtype=np.int32).view(np.dtype([('a','i4'),('b','i4'),('c','i4')])).ravel()
    def patch(name):
        ids=np.searchsorted(keys(f),keys(m[name]));assert np.array_equal(keys(f)[ids],keys(m[name]));ff=f[ids];aa,nn=facegeo(X,ff);delta=X[ff].mean(1)-X[E[ow[ids]]].mean(1);nn*=np.sign(np.einsum('ij,ij->i',nn,delta))[:,None];return ids,ff,aa,nn
    wi,wf,wa,wn=patch('wall_faces');we=ow[wi];wo=opp[wi];wk=4*we+wo;wy=np.einsum('ij,ij->i',wn,X[wf].mean(1)-X[E[we]].mean(1));assert np.all(wy>0)
    ip=patch('inlet_faces');op=patch('outlet_faces');assert len(np.unique(np.r_[wi,ip[0],op[0]]))==len(f)==len(wi)+len(ip[0])+len(op[0]);wall=np.zeros(n,bool);wall[wf.ravel()]=True;wden=np.bincount(wf.ravel(),weights=np.repeat(wa/3,3),minlength=n)
    free=np.flatnonzero(~inlet);nf=len(free);uf=np.concatenate([free+j*n for j in range(3)]);part=np.empty(ne,np.int32)
    for i,c in enumerate(cells):part[c]=i
    dist,off,di=evaluate(X,E,wf,mask,light=True,packed=True,threads=cfg.get('wall_threads',16));local=[]
    for c,v in zip(cells,nodes):
        d=np.concatenate([dist[off[j]:off[j+1]] for j in c]);o=np.r_[0,np.cumsum(np.diff(off)[c],dtype=np.int32)].astype(np.int32);local.append((X[v],np.searchsorted(v,E[c]).astype(np.int32),mask[c],d,o,cfg))
    out=pathlib.Path(a.output or (cfg['output']+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())));out.mkdir(parents=True,exist_ok=False);cfg['output']=str(out);(out/'case.json').write_text(json.dumps(cfg,indent=2));print('DD5 run',out,flush=True)
    ranks=[Rank(mp.get_context('spawn'),a.backend,d) for d in a.devices];sranks=[ScalarRank(r) for r in ranks];history=[];timings=[];base=None;peak=[0.,0.];ur=cfg['relaxation'];ki=cfg['inlet_k'];taui=cfg['inlet_tau'];initial_u=u[inlet].copy()
    def track(vals):
        for i,v in enumerate(vals):peak[i]=max(peak[i],float(v))
    def flow():
        result=both(ranks,'flow',[(u[v],k[v],nut[v]) for v in nodes]);track([r[-2] for r in result]);mats=[None]*5;rhs=np.zeros(3*n);states={}
        for c,v,l in zip(cells,nodes,result):
            mm,rr,ws,wkeys,_,_=l;vv=np.concatenate([v+j*n for j in range(3)])
            for j,(row,col) in enumerate(((vv,vv),(v,vv),(v,vv),(vv,v),(v,v))):
                shape=(3*n if j in (0,3) else n,3*n if j in (0,1,2) else n);z=globalize(mm[j],row,col,shape);mats[j]=z if mats[j] is None else mats[j]+z
            rhs[vv]+=rr
            for key,w in zip(wkeys,ws):states[int(4*c[key//4]+key%4)]=w
        return mats,rhs,np.array([states[int(j)] for j in wk])
    def payload(mode):return [(mode,u[v],k[v],tau[v],nut[v]) for v in nodes]
    def project():
        rr=both(ranks,'project',payload(2));track([r[2] for r in rr]);num=np.zeros(n);den=np.zeros(n)
        for v,(nn,dd,_,_) in zip(nodes,rr):num[v]+=nn;den[v]+=dd
        assert np.all(den>0);z=num/den;assert np.all(np.isfinite(z)) and np.all(z>=0);return z
    def scalar(mode,fix,old,audit):
        rr=both(ranks,'scalar',payload(mode));track([r[2] for r in rr]);A=None;b=np.zeros(n)
        for v,(M,f_,_,_) in zip(nodes,rr):
            mm=globalize(M,v,v,(n,n));A=mm if A is None else A+mm;b[v]+=f_
        ff=np.flatnonzero(~fix);bc=np.zeros(n);bc[fix]=old[fix];Ar=A[ff][:,ff].tocsr();br=(b-A@bc)[ff];Ar.eliminate_zeros();Ar.sort_indices()
        if len(ff)==0:return bc,dict(iterations=0,true_relative_residual=0.,met=True,breakdowns=[])
        if np.any(np.bincount(owner[ff],minlength=2)==0):raise RuntimeError('DD5 requires nonempty scalar rows on both ranks; repartition mesh')
        y,info=distributed(sranks,Ar,br,old[ff],owner[ff],cfg['scalar_rtol'],cfg['scalar_maxiter'],1,audit=audit);track([r['tracked_bytes'] for r in info['rank_setup']]);candidate=bc.copy();candidate[ff]=y;return candidate,info
    def diagnostics(w):
        vn=np.einsum('fja,fa->fj',u[wf],wn);al=-20/27*vn.sum(1);d=dict(yp=float(np.average(w[:,4]*wy/cfg['nu'],weights=wa)),max_face_mean=float(np.max(abs(vn.mean(1)+.45*al))))
        for name,(_,ff,aa,nn) in [('inlet',ip),('outlet',op)]:
            d[name+'_flux']=float(np.sum(aa*np.einsum('ij,ij->i',u[ff].mean(1),nn)));d[name+'_pressure']=float(np.average(p[ff].mean(1),weights=aa))
        d['dp']=d['inlet_pressure']-d['outlet_pressure'];d['outlet_flux_error_pct']=100*(d['outlet_flux']/(-d['inlet_flux'])-1);return d
    def save(step):
        fields=dict(X=X,E=E,u=u,p=p,k=k,tau=tau,nut=nut,it=step,node_owner=owner,cell_partition=part)
        def npz(path):
            path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**fields);tmp.replace(path)
        npz(out/'checkpoint.npz');npz(out/'checkpoints'/f'it_{step:06d}.npz');tmp=out/'history.tmp.json';tmp.write_text(json.dumps(history,indent=2));tmp.replace(out/'history.json')
    try:
        both(ranks,'init',local)
        if not a.checkpoint:nut=project()
        for j in range(1,steps+1):
            step=it0+j;t=time.perf_counter();phase={};audit=a.audit_first and j==1
            mats,rhs,w=flow();phase['flow_assembly_host_merge']=time.perf_counter()-t;A,B,D,G,C=mats;uo=u.T.ravel().copy();po=p.copy();r0=np.linalg.norm((rhs-A@uo-G@p)[uf]);c0=np.linalg.norm(D@uo-C@p);base=(max(r0,1e-14),max(c0,1e-14)) if base is None else base
            num=np.bincount(wf.ravel(),weights=np.repeat(wa*np.log(np.maximum(w[:,7],1e-8))/3,3),minlength=n);tau[wall]=np.exp(-num[wall]/wden[wall]);tau[inlet]=taui;k[inlet]=ki
            t1=time.perf_counter();pred,mi=predictor(both,ranks,A,G,rhs,uo,p,uf,owner,cfg,1,audit=audit);track([r['tracked_bytes'] for r in mi['rank_setup']]);phase['momentum']=time.perf_counter()-t1
            t1=time.perf_counter();H=np.empty((nf,3,3))
            for ii in range(3):
                for jj in range(3):H[:,ii,jj]=np.asarray(A[free+ii*n,free+jj*n]).ravel()
            H=(H+H.transpose(0,2,1))*.5
            if np.any(np.linalg.eigvalsh(H)[:,0]<=0):raise RuntimeError('non-SPD symmetric nodal block')
            Qinv=np.linalg.inv(H);ix=np.arange(nf);qr=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,:,None],Qinv.shape);qc=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,None,:],Qinv.shape);Q=coo_matrix((Qinv.ravel(),(qr.ravel(),qc.ravel())),shape=(3*nf,3*nf)).tocsr();B=B[:,uf];S=(C+B@Q@B.T).tocsr();S=((S+S.T)*.5).tocsr();S.eliminate_zeros();S.sort_indices();b=D@pred-C@p;phase['host_schur']=time.perf_counter()-t1
            t1=time.perf_counter();dp,pi=pressure(ranks,S,b,owner,a);track([r['tracked_bytes'] for r in pi['rank_setup']]);phase['pressure_setup_solve']=time.perf_counter()-t1
            uc=pred.copy();uc[uf]-=cfg['pressure_relaxation']*(Q@(B.T@dp));pc=p+cfg['pressure_relaxation']*dp;change=float(np.linalg.norm(np.r_[uc-uo,pc-po])/max(np.linalg.norm(np.r_[uc,pc]),1e-30));u=(uo+cfg['flow_relaxation']*(uc-uo)).reshape(3,n).T.copy();p=po+cfg['flow_relaxation']*(pc-po);assert np.array_equal(u[inlet],initial_u)
            row=dict(it=step,pcg=pi['pcg_iterations'],pressure_true_rtol=pi['true_relative_residual'],pressure_misses=int(pi['true_relative_residual']>a.rtol),flow_change=change,start_mom=float(r0/base[0]),start_cont=float(c0/base[1]),frozen_mom=float(np.linalg.norm((rhs-A@uc-G@pc)[uf])/base[0]),frozen_cont=float(np.linalg.norm(D@uc-C@pc)/base[1]),momentum_predictor_relative=mi['relative_residual'])
            del mats,A,B,D,G,C,H,Qinv,Q,S,rhs,qr,qc
            t1=time.perf_counter();ky,kiinfo=scalar(0,inlet,k,audit);row['negative_k']=int(np.sum(ky<1e-12));ky=np.maximum(ky,1e-12);row['k_change']=rel(ky,k);k+=ur*(ky-k);phase['k']=time.perf_counter()-t1
            t1=time.perf_counter();fix=inlet|wall;ty,tiinfo=scalar(1,fix,tau,audit);row['negative_tau']=int(np.sum(ty<1e-8));lo=np.maximum(1e-8,tau/2);hi=np.minimum(1e4,tau*2);row['tau_limited']=int(np.sum((ty[~fix]<lo[~fix])|(ty[~fix]>hi[~fix])));ty=np.clip(ty,lo,hi);ty[fix]=tau[fix];row['tau_change']=rel(ty,tau);tau+=ur*(ty-tau);phase['tau']=time.perf_counter()-t1
            t1=time.perf_counter();nut+=ur*(project()-nut);phase['nut_projection']=time.perf_counter()-t1
            if not np.all(np.isfinite(np.r_[u.ravel(),p,k,tau,nut])):raise RuntimeError('nonfinite RANS fields')
            row.update(k_iterations=kiinfo['iterations'],tau_iterations=tiinfo['iterations'],k_true_rtol=kiinfo['true_relative_residual'],tau_true_rtol=tiinfo['true_relative_residual'],scalar_misses=int(not kiinfo['met'])+int(not tiinfo['met']),scalar_breakdowns=kiinfo['breakdowns']+tiinfo['breakdowns']);timings.append(dict(step=step,seconds=time.perf_counter()-t,phase=phase,tracked_rank_phase_peak_bytes=peak.copy()))
            if audit: (out/'first_cycle_audit.json').write_text(json.dumps(dict(momentum=mi,pressure=pi,k=kiinfo,tau=tiinfo),indent=2))
            report=j==1 or j==steps or step%cfg.get('report_every',10)==0
            if report:
                tt=time.perf_counter();bb,ff,ww=flow();aa,_,dd,gg,cc=bb;row.update(diagnostics(ww),nonlinear_mom=float(np.linalg.norm((ff-aa@u.T.ravel()-gg@p)[uf])/base[0]),nonlinear_cont=float(np.linalg.norm(dd@u.T.ravel()-cc@p)/base[1]));timings[-1]['diagnostic_assembly_seconds']=time.perf_counter()-tt;del bb,ff,ww,aa,dd,gg,cc
                print(f'DD5 it={step} dP={row["dp"]:.8g} flux%={row["outlet_flux_error_pct"]:+.5g} mom={row["nonlinear_mom"]:.4e} cont={row["nonlinear_cont"]:.4e} PCG={row["pcg"]} k/tau={row["k_iterations"]}/{row["tau_iterations"]} cycle={timings[-1]["seconds"]:.3f}s',flush=True)
            history.append(row)
            chk=cfg.get('checkpoint_every',10);vt=cfg.get('vtu_every',20);vtu=(vt>0 and step%vt==0) or j==steps
            if j==steps or (chk>0 and step%chk==0):save(step)
            if vtu:write_vtu(out/'vtu'/f'flow_{step:06d}.vtu',X,E,u,p,k,tau,nut,we,wo,wn,True,part)
        result=dict(backend=a.backend,steps=steps,initial_iteration=it0,final_iteration=step,final_mom_rtol=row['nonlinear_mom'],final_cont_rtol=row['nonlinear_cont'],peak_native_buffer_bytes=max(peak),rank_phase_peak_bytes=peak,cycle_timings=timings,wall_distance=di,pressure_misses=sum(r['pressure_misses'] for r in history),scalar_misses=sum(r['scalar_misses'] for r in history),converged=max(row['flow_change'],row['k_change'],row['tau_change'])<=cfg['outer_rtol'] and max(row['nonlinear_mom'],row['nonlinear_cont'])<=cfg['global_rtol'],coordinator=cfg['dd_coordinator'])
        (out/'result.json').write_text(json.dumps(result,indent=2));print('DD5 completed',out,'converged',result['converged'],flush=True)
    finally:
        for r in ranks:r.close()
if __name__=='__main__':main()
