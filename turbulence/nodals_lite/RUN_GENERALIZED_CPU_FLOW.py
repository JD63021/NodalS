import os, argparse,ctypes as ct,json,time,pathlib,sys,resource
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'generalized_cpu'))
from generalized_patches import Ports
from a3_boundary import configure, state_audit
from a7_adaptive import CachedSampler
from patch_forces import PatchForces
from native import Native,ElementParams,arr,ptr,P,ROOT
from mesh_input import boundary
from wall_distance import evaluate
from formulation import formulation_mode, formulation_settings, note_restart_formulation
from host_memory import sample

def facegeo(X,F):
    a,b,c=X[F].transpose(1,0,2);cr=np.cross(b-a,c-a);norm=np.linalg.norm(cr,axis=1);return norm/2,cr/norm[:,None]

def run(cfg):
    if cfg.get('backend')!='cpu' or cfg.get('turbulence_model','ktau_sst')!='ktau_sst' or not cfg.get('boundaries'):
        raise ValueError('Generalized CPU runner requires named boundaries, CPU and ktau_sst')
    if cfg.get('restart_checkpoint') or cfg.get('g4c2') or cfg.get('g4d1') or cfg.get('g4b_backend','host')!='host' or cfg.get('compact_segregated'):
        raise ValueError('Fresh start, non-fused coupled CPU path only')
    if cfg.get('wall_sampling','adaptive') not in ('adaptive','centroid'):
        raise ValueError('Invalid wall sampling')
    if 'inlet_speed' in cfg:raise ValueError('Use named inlet velocities')
    cfg.setdefault('wall_sampling','adaptive')
    cfg.setdefault('adaptive_centroid_guard',True);cfg.setdefault('adaptive_tau_centroid_guard',True)
    first=next(b for b in cfg['boundaries'].values() if b['type']=='velocity_inlet')
    cfg.setdefault('inlet_k',float(first['k']));cfg.setdefault('inlet_tau',1./float(first['omega']))
    form=formulation_mode(cfg)
    if form!=0:raise ValueError('Generalized CPU force recovery requires invariant Bazilevs symmetric degree-six')
    print("FORMULATION", formulation_settings(cfg), flush=True)
    precision=cfg.setdefault("bf3_precision","fp64")
    if precision not in ("fp32","fp64","full32"):raise ValueError("bf3_precision must be fp32, fp64 or full32")
    os.environ["NODALS_BF3_MOMENTS"]=precision if precision in ("fp32","full32") else "stabilized"
    scalar_variant=cfg.setdefault("scalar_reconstruction","baseline")
    if scalar_variant not in ("baseline","direct"):raise ValueError("scalar_reconstruction must be baseline or direct")
    if scalar_variant=="direct":
        if precision!="full32":raise ValueError("direct scalar experiment uses full32 momentum in both arms")
        os.environ["NODALS_BF3_MOMENTS"]="full32_direct"
    if cfg.get('wall_profile','fused') not in ('fused','split'):raise ValueError('invalid wall_profile')
    if cfg.get('wall_profile')=='split':
        if not (precision=='full32' and scalar_variant=='direct' and cfg.get('bf3') and cfg.get('optimized_quadrature') is True and cfg.get('fast_interior')==2 and cfg.get('momentum_mode')=='coupled' and not cfg.get('compact_segregated')):raise ValueError('split profile requires full32 coupled BF3 and S1')
        os.environ['NODALS_BF3_MOMENTS']='full32_wall_split'

    if cfg.get('scalar_execution','mixed')=='split' and (cfg.get('wall_profile')!='split' or cfg.get('g4d1') or not cfg.get('bf3') or cfg.get('optimized_quadrature') is not True):raise ValueError('S3 requires split-wall S1, BF3, 4/27 quadrature and non-fused scalar route')
    host_lean=cfg.get("host_lean",True);host_setup={}
    start=time.perf_counter();t=start;m=np.load(cfg['mesh']);X=arr(m['X']);E=arr(m['E'],np.int32).copy();n=len(X);ne=len(E);nu=cfg['nu'];mode=cfg['momentum_mode'];ur=cfg['relaxation'];steps=cfg['outer_maxiter'];fixed=cfg.get('fixed_iterations',False);otol=cfg['outer_rtol'];gtol=cfg.get('global_rtol');bf=cfg['bf3'];optimized=cfg.get("optimized_quadrature",False);compact=cfg.get('compact_segregated',False);
    if cfg.get('fast_interior',0) in (2,3) and optimized is not True:raise ValueError('M6F integrated moments require optimized_quadrature=true (four-point stabilization)')
    if cfg.get("g4c2") and (not cfg.get("g4c_schur") or (cfg["backend"]=="gpu" and cfg.get("amg_backend")!="pmis") or cfg.get("audit_g4b") and not cfg.get("audit_g4c")):raise ValueError("G4C2 requires G4C1 and PMIS on GPU; BC audit requires audit_g4c")
    if cfg.get("g4d1") and (not cfg.get("g4c2") or not cfg.get("host_parallel",True)):raise ValueError("G4D1 requires G4C2 and host symbolic setup")
    if compact and (mode!='segregated' or cfg['simple_maxiter']!=1 or not optimized):raise ValueError('compact explicit cross terms require optimized single-cycle segregated momentum')
    out=pathlib.Path(cfg['output']);out.mkdir(parents=True,exist_ok=True);(out/'case.json').write_text(json.dumps(cfg,indent=2))
    if host_lean:
        for a in range(0,ne,65536):
            e=E[a:a+65536];J=(X[e[:,1:]]-X[e[:,:1]]).transpose(0,2,1);neg=np.linalg.det(J)<0;e[neg,1:3]=e[neg,1:3][:,::-1]
        del e,J,neg
    else:
        J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);neg=np.linalg.det(J)<0;E[neg,1:3]=E[neg,1:3][:,::-1];del J
    host_setup['orientation']=sample()
    faces,owner,opp=boundary(E); tags=np.full(len(faces),-1,np.int8)
    # exact face matching by lexicographic structured keys; every exterior face tagged once
    key=lambda f: np.ascontiguousarray(np.sort(f,axis=1),dtype=np.int64).view(np.dtype([('a','i8'),('b','i8'),('c','i8')])).ravel()
    fk=key(faces);order=np.argsort(fk);sortedkey=fk[order]
    for i,name in enumerate(('wall_faces','inlet_faces','outlet_faces')):
        F=m[name];v=key(F);j=np.searchsorted(sortedkey,v)
        if np.any(j>=len(faces)) or not np.all(sortedkey[j]==v):raise ValueError('tag not an exterior face: '+name)
        ids=order[j]
        if len(np.unique(ids))!=len(ids) or np.any(tags[ids]>=0):raise ValueError('duplicate boundary face')
        tags[ids]=i
    if np.any(tags<0) or not all(np.any(tags==i) for i in range(3)):raise ValueError('missing boundary tags')
    ports=Ports(cfg,m,X,E,faces,owner,tags)
    outlet_load=ports.pressure_rhs(float(cfg.get('density',1.)))
    if host_lean:
        del fk,order,sortedkey,F,v,j,ids
    host_setup["boundary"]=sample()
    wf=faces[tags==0];we=owner[tags==0];wo=opp[tags==0];wa,wn=facegeo(X,wf);delta=X[wf].mean(1)-X[E[we]].mean(1);sg=np.sign(np.einsum('ij,ij->i',wn,delta));wn*=sg[:,None];wy=np.einsum('ij,ij->i',wn,delta);assert np.all(wy>0)
    wall=np.zeros(n,bool);wall[wf.ravel()]=True;inlet=np.zeros(n,bool);inlet[faces[tags==1].ravel()]=True;mask=np.zeros(ne,np.int32);np.bitwise_or.at(mask,we,1<<wo)
    phys,turb,patch_ids,patch_names,_=configure(m,wf,we,wo,mask,bf)
    if cfg['wall_sampling']=='centroid' and not np.all(phys):raise ValueError('Slip walls require adaptive uploaded zero-traction states')
    wall[:]=False;wall[wf[turb].ravel()]=True
    wden=np.bincount(wf[turb].ravel(),weights=np.repeat(wa[turb]/3,3),minlength=n);uf=np.concatenate([np.flatnonzero(~inlet)+a*n for a in range(3)]);freek=np.flatnonzero(~inlet);fixedt=np.flatnonzero(inlet|wall);freet=np.flatnonzero(~(inlet|wall))
    bc=np.zeros(3*n);bc.reshape(3,n)[:,inlet]=m['inlet_velocity'][inlet].T;x=np.r_[arr(m['initial_velocity'].T).ravel(),np.zeros(n)];x[:3*n].reshape(3,n)[:,inlet]=bc.reshape(3,n)[:,inlet]
    if 'inlet_speed' in cfg:
        if 'inlet_direction' not in m:raise ValueError('inlet_speed requires imported normal direction')
        bc.reshape(3,n)[:,inlet]=cfg['inlet_speed']*m['inlet_direction'][:,None];x[:3*n].reshape(3,n)[:,inlet]=bc.reshape(3,n)[:,inlet]
    ki=cfg['inlet_k'];taui=cfg['inlet_tau'];k=np.full(n,ki);tau=np.full(n,taui)
    v,kbc,tbc=ports.inlet_values(bc.reshape(3,n).T,ki,taui)
    bc[:]=v.T.ravel();x[:3*n].reshape(3,n)[:,inlet]=v[inlet].T
    k[inlet]=kbc[inlet];tau[inlet]=tbc[inlet]
    mesh_seconds=time.perf_counter()-t;t=time.perf_counter();dist,dist_offsets,wall_info=evaluate(X,E,wf[turb],mask if bf else np.zeros_like(mask),light=bool(optimized) and optimized!="full",threads=cfg.get('wall_threads',16),packed=cfg.get('packed_wall_distance',True),reference=cfg.get('wall_distance_reference',False),formulation=form)
    distance_seconds=time.perf_counter()-t;t=time.perf_counter();
    host_setup["distance"]=sample()
    native=Native(X,E,mask,ElementParams(nu,cfg['graddiv'],cfg['supg'],cfg['pspg'],int(bf),form),cfg['backend'],dist,optimized,cfg.get('amg_refresh','cached'),cfg.get('persistent_flow',False),compact,cfg.get('fast_interior',False),cfg.get('compact_walls',False),dist_offsets=dist_offsets,host_lean=host_lean,host_threads=cfg.get("host_threads",16) if cfg.get("host_parallel",True) else 0,g4b_backend=cfg.get("g4b_backend","host"),audit_g4b=cfg.get("audit_g4b",False),g4c2=cfg.get("g4c2",False),g4c2_audit=cfg.get("audit_g4c",False) or cfg.get("audit_nodal_blocks",False),nut_projection=cfg.get("nut_projection","baseline"),scalar_execution=cfg.get("scalar_execution","mixed"));windex=np.searchsorted(native.wall_keys,4*we+wo);assert np.array_equal(native.wall_keys[windex],4*we+wo);pattern_seconds=time.perf_counter()-t
    sampler=CachedSampler(cfg,X,E,wf,we,wo,phys,mask,native,m) if cfg['wall_sampling']=='adaptive' else None
    patch_forces=PatchForces(X,E,wf,patch_ids,patch_names,cfg)
    latest_states=latest_sampling=None
    pressure_audited=False
    def wall_values(ws):
        w=ws[windex] if ws.ndim==2 else ws[we,wo];om=w[turb,7];num=np.bincount(wf[turb].ravel(),weights=np.repeat(wa[turb]*np.log(np.maximum(om,1e-8))/3,3),minlength=n);tb=tau.copy();tb[wall]=np.exp(-num[wall]/wden[wall]);tb[inlet]=tbc[inlet];return w,tb
    def assemble(commit=False):
        nonlocal latest_states,latest_sampling,pressure_audited
        if sampler is not None:
            latest_states,latest_sampling=sampler.compute(x[:3*n].reshape(3,n).T,k,commit=commit)
        blocks,rhs,ws=native.flow(x[:3*n],nut,k,reduce=(uf,bc),pressure=x[3*n:])
        rhs+=outlet_load
        if not pressure_audited:
            from pressure_audit import check_pressure_shift
            check_pressure_shift(blocks,uf,ports,cfg,out)
            pressure_audited=True
        states,_=wall_values(ws)
        if sampler is not None:
            if not np.allclose(states,latest_states,rtol=1e-12,atol=1e-13):raise RuntimeError('CPU uploaded wall state parity failed')
        else:
            latest_states=states.copy();latest_sampling=np.zeros((len(wf),9));latest_sampling[:,2:5]=wy[:,None];latest_sampling[:,5:9]=states[:,6,None]
        return blocks,rhs,ws
    def residual(blocks,rhs):
        A,B,D,G,C=blocks;return (rhs-A@x[:3*n]-G@x[3*n:])[uf],D@x[:3*n]-C@x[3*n:]
    def scalar(which,bcv,free,old):
        if cfg.get("g4d1"):return native.scalar_g4d1(x[:3*n],k,tau,which,bcv,free,old,cfg["scalar_rtol"],cfg["scalar_maxiter"],cfg.get("audit_g4d1",False))
        H,f=native.scalar(x[:3*n],k,tau,which);tt=time.perf_counter()
        if native.host_ops:M,act=native.reduce("scalar_"+str(which),H,free,free,bcv);rhs=f[free]-act
        else:M=H[free][:,free].tocsr();rhs=(f-H@bcv)[free]
        native.stats['host_scalar_bc']=native.stats.get('host_scalar_bc',0)+time.perf_counter()-tt
        v,it,rel=native.bic(M,rhs,old[free],cfg['scalar_rtol'],cfg['scalar_maxiter']);y=bcv.copy();y[free]=v;return y,it,rel
    def diagnostics(ws):
        w,_=wall_values(ws);uv=x[:3*n].reshape(3,n).T;pv=x[3*n:];vn=np.einsum('fja,fa->fj',uv[wf],wn);alpha=-20/27*vn.sum(1) if bf else np.zeros(len(wf));mean=vn.mean(1)+.45*alpha
        d=dict(yp=float(np.average(latest_sampling[phys,8],weights=wa[phys])),max_face_mean=float(np.max(abs(mean))),wall_peak_3point=float(max(np.max(abs(vn@np.roll([2/3,1/6,1/6],j)+27*(2/3)*(1/6)**2*alpha)) for j in range(3))))
        for name,tag in [('inlet',1),('outlet',2)]:
            f=faces[tags==tag];a,norm=facegeo(X,f);delta=X[f].mean(1)-X[E[owner[tags==tag]]].mean(1);norm*=np.sign(np.einsum('ij,ij->i',norm,delta))[:,None];d[name+'_flux']=float(np.sum(a*np.einsum('ij,ij->i',uv[f].mean(1),norm)));d[name+'_pressure']=float(np.average(pv[f].mean(1),weights=a))
        d['dp']=d['inlet_pressure']-d['outlet_pressure'];d['outlet_flux_error_pct']=100*(d['outlet_flux']/(-d['inlet_flux'])-1)
        d['wall_model_shear_kinematic']=float(np.average(w[phys,4]**2,weights=wa[phys]));ia=facegeo(X,faces[tags==1])[0].sum();ub=-d['inlet_flux']/ia;d['wall_model_cf']=2*d['wall_model_shear_kinematic']/ub**2
        if 'section_nodes' in m:
            ids=m['section_nodes'];tri=m['section_tri'];area=m['section_area'];s=m['section_s'];axis=m['axis'];D=float(m['diameter']);U=-d['inlet_flux']/area.sum();p=np.sum(pv[ids][:,tri].mean(2)*area,axis=1)/area.sum();q=np.sum((uv@axis)[ids][:,tri].mean(2)*area,axis=1)/area.sum();sel=(s>=.4*s[-1])&(s<=.8*s[-1]);fp=2*D*(-np.polyfit(s[sel],p[sel],1)[0])/U**2;fw=8*np.sum(wa*w[:,5]*(w[:,:3]@axis))/wa.sum()/U**2;Re=U*D/nu;moody=.02
            for _ in range(50):moody=1/(-2*np.log10(2.51/(Re*np.sqrt(moody))))**2
            d.update(f_wall=float(fw),f_pressure=float(fp),moody=float(moody),Re=float(Re),whole_moody_pct=float(100*(2*D*d['dp']/(s[-1]*U**2*moody)-1)),section_flux_error_pct=float(100*np.max(abs(q/U-1))),quarter_moody_pct=(100*(2*D*(-np.diff(np.interp(np.linspace(0,s[-1],5),s,p)))/(s[-1]/4)/U**2/moody-1)).tolist(),pmean=p.tolist(),bulk=q.tolist())
            if cfg.get('pipe50_diagnostics',False):
                zface=(X[wf].mean(1)@axis)-(X[ids[0]].mean(0)@axis);quarter=np.minimum(3,np.maximum(0,np.floor(4*zface/s[-1]).astype(int)));shear=w[:,5]*(w[:,:3]@axis);fq=8*np.bincount(quarter,weights=wa*shear,minlength=4)/np.bincount(quarter,weights=wa,minlength=4)/U**2;d.update(quarter_wall_moody_pct=(100*(fq/moody-1)).tolist(),yplus_min=float(np.min(latest_sampling[phys,8])),yplus_max=float(np.max(latest_sampling[phys,8])),wall_friction_error_pct=float(100*(fw/moody-1)),developed_moody_pct=float(100*(fp/moody-1)))
        d['ports']=ports.diagnostics(uv,pv,cfg.get('density',1.))
        d['adaptive_sampling']=sampler.report(latest_sampling,patch_ids,patch_names,wa) if sampler is not None else {}
        d.update(state_audit(w,phys,wa,wn,mean,patch_ids,patch_names))
        return d
    source_iteration=0
    if not cfg.get('restart_checkpoint') and cfg.get('initialization')=='potential':
        with np.load(cfg['potential_initial_file']) as initial:
            u0=arr(initial['u'])
        if u0.shape!=(n,3) or not np.all(np.isfinite(u0)):raise ValueError('Invalid saved potential velocity')
        if not np.array_equal(u0[inlet].T,bc.reshape(3,n)[:,inlet]):raise ValueError('Potential field inlet differs from prescribed inlet')
        x[:3*n]=u0.T.ravel()
        print('FRESH START: saved iteration-zero potential velocity; p=0, uniform inlet k/tau; no converged restart',flush=True)
    if cfg.get('restart_checkpoint'):
        with np.load(cfg['restart_checkpoint']) as cp:
            note_restart_formulation(cp,cfg)
            if not np.array_equal(cp['X'],X) or not np.array_equal(cp['E'],E):raise ValueError('restart geometry/connectivity differs')
            if 'physical_settings' in cp:
                saved=json.loads(str(cp['physical_settings']));current={key:cfg.get(key) for key in saved}
                if saved!=current:raise ValueError(f'restart physical settings differ: {saved} vs {current}')
            u=arr(cp['u']);pv=arr(cp['p']);k=arr(cp['k']).copy();tau=arr(cp['tau']).copy();nut=arr(cp['nut']).copy();source_iteration=int(cp['it']);x=np.r_[u.T.ravel(),pv]
        if not np.array_equal(x[:3*n].reshape(3,n)[:,inlet],bc.reshape(3,n)[:,inlet]):raise ValueError('restart inlet differs')
        if not np.all(np.isfinite(np.r_[x,k,tau,nut])) or np.any(k<0) or np.any(tau<=0) or np.any(nut<0):raise ValueError('invalid restart fields')
        initial_nut_seconds=0.;print('RESTART source iteration',source_iteration,flush=True)
    else:
        nut=native.scalar(x[:3*n],k,tau,2);initial_nut_seconds=native.stats.get('nut_projection',0.)
    history=[];base=None;converged=False;loopstart=time.perf_counter();last_diag=None
    cycle_timings=[]
    def save_checkpoint(step):
        fields=dict(X=X,E=E,u=x[:3*n].reshape(3,n).T,p=x[3*n:],k=k,tau=tau,nut=nut,it=source_iteration+step,source_iteration=source_iteration,residual_base=np.asarray(base),formulation_settings=json.dumps(formulation_settings(cfg)),physical_settings=json.dumps({key:cfg.get(key) for key in ("nu","inlet_speed","inlet_k","inlet_tau","bf3","graddiv","supg","pspg")}))
        if sampler is not None:
            cp_states,cp_sampling=sampler.compute(x[:3*n].reshape(3,n).T,k,commit=False,upload=False)
            fields['adaptive_wall_states']=cp_states[sampler.mesh_order];fields['adaptive_sampling']=cp_sampling[sampler.mesh_order]
        np.savez(out/'checkpoint.tmp.npz',**fields);(out/'checkpoint.tmp.npz').replace(out/'checkpoint.npz')
        if cfg.get('archive_checkpoints',False):
            d=out/'checkpoints';d.mkdir(exist_ok=True);tmp=d/'checkpoint.tmp.npz';np.savez(tmp,**fields);tmp.replace(d/f'it_{source_iteration+step:06d}.npz')
        (out/'history.tmp.json').write_text(json.dumps(history));(out/'history.tmp.json').replace(out/'history.json')
    def save_vtu(step):
        from vtu_output import write_vtu
        write_vtu(out/'vtu'/f'flow_{source_iteration+step:06d}.vtu',X,E,x[:3*n].reshape(3,n).T,x[3*n:],k,tau,nut,we,wo,wn,bf)

    def publish_history():
        (out/'history.tmp.json').write_text(json.dumps(history));(out/'history.tmp.json').replace(out/'history.json')
    if cfg.get('vtu_every',0)>0 and not cfg.get('restart_checkpoint'):save_vtu(0)
    for step in range(1,steps+1):
        cycle_start=time.perf_counter();before=native.stats.copy();native.cycle_peak=0;native.host_cycle_samples={}
        blocks,rhs,ws=assemble(commit=True);w,tb=wall_values(ws);tau[fixedt]=tb[fixedt]
        if native.g4c2:
            local=tuple(max(float(z),1e-14) for z in native.g4c2_norms);rm=rc=None
            if native.g4c2_audit:
                rm,rc=residual(blocks,rhs);ref=np.array([np.linalg.norm(rm),np.linalg.norm(rc)]);err=np.max(abs(ref-native.g4c2_norms)/np.maximum(ref,1e-14));print('G4C2_FROZEN_NORM_AUDIT',err,flush=True)
                if err>1e-9:raise RuntimeError('G4C2 frozen residual norm mismatch')
        else:rm,rc=residual(blocks,rhs);local=(max(np.linalg.norm(rm),1e-14),max(np.linalg.norm(rc),1e-14))
        if base is None:
            A,B,D,G,C=blocks;us=max(float(np.linalg.norm(bc.reshape(3,n).T,axis=1).max()),1e-12)
            scale_u=np.full(3*n,us)
            base=(max(local[0],1e-3*float(np.linalg.norm((abs(A)@scale_u)[uf]))),max(local[1],1e-3*float(np.linalg.norm(abs(D)@scale_u))))
            print('NONLINEAR_RESIDUAL_SCALE',base,flush=True)
        scales=local if cfg['simple_normalization']=='local' else base
        uv,pv,h=native.simple(blocks,rhs,bc,uf,x[:3*n],x[3*n:],cfg,scales);y=np.r_[bc.copy(),pv];y[uf]=uv;change=float(np.linalg.norm(y-x)/max(np.linalg.norm(y),1e-30));x+=cfg.get('flow_relaxation',ur)*(y-x)
        if host_lean:
            del blocks,rhs,ws,rm,rc,w,uv,pv,y
            native.host_sample("momentum_released")
        kb=np.zeros(n);kb[inlet]=kbc[inlet];ky,kit,kr=scalar(0,kb,freek,k);negk=int(np.sum(ky<1e-12));ky=np.maximum(ky,1e-12);kc=float(np.linalg.norm(ky-k)/np.linalg.norm(k));k+=ur*(ky-k);tb0=np.zeros(n);tb0[fixedt]=tb[fixedt];ty,tit,tr=scalar(1,tb0,freet,tau);negt=int(np.sum(ty<1e-8));lo=np.maximum(1e-8,tau/2);hi=np.minimum(1e4,tau*2);limits=int(np.sum((ty[freet]<lo[freet])|(ty[freet]>hi[freet])));ty=np.clip(ty,lo,hi);ty[fixedt]=tb[fixedt];tc=float(np.linalg.norm(ty-tau)/np.linalg.norm(tau));tau+=ur*(ty-tau);nut+=ur*(native.scalar(x[:3*n],k,tau,2)-nut)
        if not np.all(np.isfinite(np.r_[x,k,tau,nut])):raise RuntimeError('nonfinite RANS')
        row=dict(it=step,simple_iterations=len(h),simple_mom=h[-1]['rm'],simple_cont=h[-1]['rc'],simple_miss=max(h[-1]['rm'],h[-1]['rc'])>=cfg['simple_rtol'],pcg=sum(v['pcg'] for v in h),pressure_misses=sum(v['miss'] for v in h),pressure_true_rtol=h[-1]['pressure'],k_iterations=kit,tau_iterations=tit,k_true_rtol=kr,tau_true_rtol=tr,scalar_misses=int(kr>cfg['scalar_rtol'])+int(tr>cfg['scalar_rtol']),flow_change=change,k_change=kc,tau_change=tc,negative_k=negk,negative_tau=negt,tau_limited=limits,start_mom=float(local[0]/base[0]),start_cont=float(local[1]/base[1]))
        cycle_timings.append(dict(step=step,peak_native_buffer_bytes=native.cycle_peak,retained_flow_bytes=native.retained_flow,seconds=time.perf_counter()-cycle_start,host_samples=native.host_cycle_samples.copy(),timing={key:value-before.get(key,0) for key,value in native.stats.items()}))
        if step==steps or ((not fixed or cfg.get('fixed_run_outputs',False)) and (step==1 or step%cfg.get('report_every',10)==0 or max(change,kc,tc)<otol)):
            # Reassembly for true nonlinear residual; separately timed, not counted in production phase times.
            saved=native.stats.copy();tt=time.perf_counter();bb,ff,ww=assemble();r1,r2=residual(bb,ff);last_diag=diagnostics(ww);row.update(last_diag,nonlinear_mom=float(np.linalg.norm(r1)/base[0]),nonlinear_cont=float(np.linalg.norm(r2)/base[1]));native.stats=saved;native.record('diagnostics',tt);del bb,ff,ww
            print(f'{mode} outer={step} simple={len(h)} global_mom={row["nonlinear_mom"]:.3e} global_cont={row["nonlinear_cont"]:.3e} dP={last_diag["dp"]:.7g} y+={last_diag["yp"]:.3f}',flush=True)
        if 'nonlinear_mom' in row:
            row['nonlinear_mom_abs']=row['nonlinear_mom']*base[0];row['nonlinear_cont_abs']=row['nonlinear_cont']*base[1]
        timings=cycle_timings[-1]['timing'];row.update(production_seconds=cycle_timings[-1]['seconds'],timing=timings,amg_rebuilt=bool(timings.get('pmis_initial_build',0)>0),amg_build_seconds=timings.get('pmis_initial_build',0),amg_reuse_seconds=timings.get('pmis_fine_refresh',0),diagnostic_seconds=native.stats.get('diagnostics',0)-before.get('diagnostics',0),full_momentum_predictor_relative=h[-1]['predictor'])
        row.update(peak_native_buffer_bytes=native.peak,pressure_cache_bytes=getattr(native,'pressure_cache_bytes',0))
        if step==1 or step==steps or step%cfg.get('force_every',20)==0 or (not fixed and max(change,kc,tc)<otol):
            if 'nonlinear_mom' not in row:
                # Recompute final wall state at current fields, without advancing geometry cache.
                if sampler is not None:latest_states,latest_sampling=sampler.compute(x[:3*n].reshape(3,n).T,k,commit=False)
                else:
                    bb,ff,ww=assemble();del bb,ff,ww
            row['wall_patches']=patch_forces.evaluate(cfg,x[:3*n].reshape(3,n).T,x[3*n:],nut,latest_states,latest_sampling)
            row['adaptive_sampling']=sampler.report(latest_sampling,patch_ids,patch_names,wa) if sampler is not None else {}
        history.append(row);publish_history()
        if cfg.get('backend')=='gpu':print(f'AMG it={step} rebuilt={int(row["amg_rebuilt"])} build_s={row["amg_build_seconds"]:.6f} reuse_s={row["amg_reuse_seconds"]:.6f} PCG={row["pcg"]} pressure_rel={row["pressure_true_rtol"]:.4e} k/tau={kit}/{tit} prod_s={row["production_seconds"]:.4f}',flush=True)
        if cfg.get('vtu_every',0)>0 and step%cfg['vtu_every']==0:save_vtu(step)
        if not fixed and step>=20 and max(change,kc,tc)<otol and (gtol is None or max(row['nonlinear_mom'],row['nonlinear_cont'])<=gtol):converged=True;break
        if (not fixed or cfg.get('fixed_run_outputs',False)) and cfg.get('checkpoint_every',0)>0 and step%cfg['checkpoint_every']==0:
            save_checkpoint(step)
            if cfg.get('pipe50_diagnostics',False) and 'f_wall' in row:
                print(f'MOODY it={step} wall={row["wall_friction_error_pct"]:+.3f}% whole={row["whole_moody_pct"]:+.3f}% slope={row["developed_moody_pct"]:+.3f}% flux={row["outlet_flux_error_pct"]:+.3e}% pcg={row["pcg"]} k/tau={kit}/{tit} prod_s={cycle_timings[-1]["seconds"]:.4f}',flush=True)
    native.host_sample("pre_output");loop_seconds=time.perf_counter()-loopstart;d=dict(backend=cfg['backend'],mode=mode,tets=ne,nodes=n,steps=step,converged=converged,fixed_iterations=fixed,total_simple=sum(r['simple_iterations'] for r in history),total_pcg=sum(r['pcg'] for r in history),inner_misses=sum(r['simple_miss'] for r in history),pressure_misses=sum(r['pressure_misses'] for r in history),scalar_misses=sum(r['scalar_misses'] for r in history),negative_candidates=sum(r['negative_k']+r['negative_tau'] for r in history),amg_levels=native.pmis_levels if native.pmis_active else [a.shape[0] for a in native.amg.A],amg_backend=cfg.get("amg_backend","legacy"),amg_smoother=cfg.get("amg_smoother","legacy"),pmis_retained_bytes=native.pmis_retained,pmis_complexity=native.pmis_complexity,final_mom_rtol=row['nonlinear_mom'],final_cont_rtol=row['nonlinear_cont'],mesh_seconds=mesh_seconds,wall_distance_seconds=distance_seconds,pattern_seconds=pattern_seconds,loop_seconds=loop_seconds,initial_nut_seconds=initial_nut_seconds,seconds=time.perf_counter()-start,timing=native.stats,cycle_timings=cycle_timings,optimized_quadrature=optimized,amg_refresh=native.amg_refresh,peak_native_buffer_bytes=native.peak,retained_flow_bytes=native.retained_flow,compact_segregated=compact,persistent_flow=native.persistent,fast_interior=native.fast_interior,compact_walls=native.advanced,phase_peak_bytes=native.phase_peak,host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**wall_info,**last_diag)
    d.update(source_iteration=source_iteration,bf3_lowrank=cfg.get('bf3_lowrank',False),g4d1=cfg.get("g4d1",False),audit_g4d1=cfg.get("audit_g4d1",False),scalar_rtol=cfg["scalar_rtol"],scalar_maxiter=cfg["scalar_maxiter"],g4c2=cfg.get("g4c2",False),g4c_schur=cfg.get("g4c_schur",False),audit_g4c=cfg.get("audit_g4c",False),g4b_backend=cfg.get("g4b_backend","host"),audit_g4b=cfg.get("audit_g4b",False),nodal_block_backend=cfg.get('nodal_block_backend','host'),audit_nodal_blocks=cfg.get('audit_nodal_blocks',False),host_threads_actual=native.host_ops.actual if native.host_ops else 0,host_lean=host_lean,host_setup_samples=host_setup,host_phase_samples=native.host_samples)
    d['pressure_cache_bytes']=getattr(native,'pressure_cache_bytes',0)
    d['wall_patches']=history[-1].get('wall_patches',{})
    save_checkpoint(step);
    if cfg.get('vtu_every',0)>0 and step%cfg['vtu_every']!=0:save_vtu(step)
    (out/'result.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2));return 0 if fixed or converged else 3
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--backend',choices=['cpu','gpu']);a=p.parse_args();cfg=json.loads(pathlib.Path(a.case).read_text());
    if a.backend:cfg['backend']=a.backend;cfg['output']+='_'+a.backend
    sys.exit(run(cfg))
