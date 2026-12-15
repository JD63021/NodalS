import os, argparse,ctypes as ct,json,time,pathlib,sys,resource
import numpy as np
from native_a9_omega import Native,ElementParams,arr,ptr,P,ROOT
from mesh_input import boundary
from wall_distance import evaluate
from host_memory import sample

def facegeo(X,F):
    a,b,c=X[F].transpose(1,0,2);cr=np.cross(b-a,c-a);norm=np.linalg.norm(cr,axis=1);return norm/2,cr/norm[:,None]

def run(cfg):
    if cfg.get("restart_checkpoint"):raise ValueError("A9 initial validation requires fresh initialization")
    print("A9 DIRECT k-omega SST; omega is the solved P1 scalar; legacy tau_* history aliases refer to omega",flush=True)
    laminar=False
    if cfg.get('turbulence_model')!='komega_sst':raise ValueError('A9 omega runner requires komega_sst')
    if laminar and (not cfg.get('bf3') or cfg.get('g4c2') or cfg.get('g4d1')):raise ValueError('A2 uses BF3 and standard host reduction')
    if laminar:print('LAMINAR: nu_t=0; no k/tau solves; existing centroid Spalding traction (viscous limit)',flush=True)
    precision=cfg.setdefault("bf3_precision","fp64")
    if precision not in ("fp32","fp64","full32"):raise ValueError("bf3_precision must be fp32, fp64 or full32")
    os.environ["NODALS_BF3_MOMENTS"]=precision if precision in ("fp32","full32") else "stabilized"
    scalar_variant=cfg.setdefault("scalar_reconstruction","baseline")
    if scalar_variant not in ("baseline","direct"):raise ValueError("scalar_reconstruction must be baseline or direct")
    if scalar_variant=="direct":
        if precision!="full32":raise ValueError("direct scalar experiment uses full32 momentum in both arms")
        os.environ["NODALS_BF3_MOMENTS"]="full32_direct"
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
    ports=None
    if 'boundaries' in cfg:
        from generalized_patches import Ports
        ports=Ports(cfg,m,X,E,faces,owner,tags)
    if host_lean:
        del fk,order,sortedkey,F,v,j,ids
    host_setup["boundary"]=sample()
    wf=faces[tags==0];we=owner[tags==0];wo=opp[tags==0];wa,wn=facegeo(X,wf);delta=X[wf].mean(1)-X[E[we]].mean(1);sg=np.sign(np.einsum('ij,ij->i',wn,delta));wn*=sg[:,None];wy=np.einsum('ij,ij->i',wn,delta);assert np.all(wy>0)
    wall=np.zeros(n,bool);wall[wf.ravel()]=True;inlet=np.zeros(n,bool);inlet[faces[tags==1].ravel()]=True;mask=np.zeros(ne,np.int32);np.bitwise_or.at(mask,we,1<<wo)
    from a3_boundary import configure, audit_distance, state_audit
    phys,turb,patch_ids,patch_names,mask=configure(m,wf,we,wo,mask,bf)
    wall[:]=False;wall[wf[turb].ravel()]=True
    wden=np.bincount(wf[turb].ravel(),weights=np.repeat(wa[turb]/3,3),minlength=n);uf=np.concatenate([np.flatnonzero(~inlet)+a*n for a in range(3)]);freek=np.flatnonzero(~inlet);fixedt=np.flatnonzero(inlet|wall);freet=np.flatnonzero(~(inlet|wall))
    bc=np.zeros(3*n);bc.reshape(3,n)[:,inlet]=m['inlet_velocity'][inlet].T;x=np.r_[arr(m['initial_velocity'].T).ravel(),np.zeros(n)];x[:3*n].reshape(3,n)[:,inlet]=bc.reshape(3,n)[:,inlet]
    if 'inlet_speed' in cfg:
        if 'inlet_direction' not in m:raise ValueError('inlet_speed requires imported normal direction')
        bc.reshape(3,n)[:,inlet]=cfg['inlet_speed']*m['inlet_direction'][:,None];x[:3*n].reshape(3,n)[:,inlet]=bc.reshape(3,n)[:,inlet]
    ki=cfg['inlet_k'];taui=float(cfg['inlet_omega'] if 'inlet_omega' in cfg else 1./cfg['inlet_tau']);assert np.isfinite(taui) and taui>0;cfg['inlet_omega']=taui;k=np.full(n,ki);tau=np.full(n,taui)
    inlet_k_values=k.copy();inlet_scalar_values=tau.copy()
    if ports is not None:
        v,inlet_k_values,inlet_scalar_values=ports.inlet_values(bc.reshape(3,n).T,ki,taui,direct_omega=True)
        bc[:]=v.T.ravel();x[:3*n].reshape(3,n)[:,inlet]=v[inlet].T
        k[inlet]=inlet_k_values[inlet];tau[inlet]=inlet_scalar_values[inlet]
    mesh_seconds=time.perf_counter()-t;t=time.perf_counter();dist,dist_offsets,wall_info=evaluate(X,E,wf[turb],(mask & 15) if bf else np.zeros_like(mask),light=bool(optimized) and optimized!="full",threads=cfg.get('wall_threads',16),packed=cfg.get('packed_wall_distance',True),reference=cfg.get('wall_distance_reference',False))
    if cfg.get('a3_channel_audit',False):audit_distance(X,E,mask & 15,dist,dist_offsets,optimized,float(m['height']))
    distance_seconds=time.perf_counter()-t;t=time.perf_counter();
    host_setup["distance"]=sample()
    from a9_native_build import ensure_native_variant
    ensure_native_variant(cfg["backend"])
    native=Native(X,E,mask,ElementParams(nu,cfg['graddiv'],cfg['supg'],cfg['pspg'],int(bf)),cfg['backend'],dist,optimized,cfg.get('amg_refresh','cached'),cfg.get('persistent_flow',False),compact,cfg.get('fast_interior',False),cfg.get('compact_walls',False),dist_offsets=dist_offsets,host_lean=host_lean,host_threads=cfg.get("host_threads",16) if cfg.get("host_parallel",True) else 0,g4b_backend=cfg.get("g4b_backend","host"),audit_g4b=cfg.get("audit_g4b",False),g4c2=cfg.get("g4c2",False),g4c2_audit=cfg.get("audit_g4c",False) or cfg.get("audit_nodal_blocks",False),nut_projection=cfg.get("nut_projection","baseline"));windex=np.searchsorted(native.wall_keys,4*we+wo);assert np.array_equal(native.wall_keys[windex],4*we+wo);pattern_seconds=time.perf_counter()-t
    def wall_values(ws):
        w=ws[windex] if ws.ndim==2 else ws[we,wo];om=w[turb,7];num=np.bincount(wf[turb].ravel(),weights=np.repeat(wa[turb]*np.log(np.maximum(om,1e-8))/3,3),minlength=n);tb=tau.copy();tb[wall]=np.exp(num[wall]/wden[wall]);tb[inlet]=inlet_scalar_values[inlet];return w,tb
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
        d=dict(yp=float(np.average(w[phys,6],weights=wa[phys])),max_face_mean=float(np.max(abs(mean))),wall_peak_3point=float(max(np.max(abs(vn@np.roll([2/3,1/6,1/6],j)+27*(2/3)*(1/6)**2*alpha)) for j in range(3))))
        for name,tag in [('inlet',1),('outlet',2)]:
            f=faces[tags==tag];a,norm=facegeo(X,f);delta=X[f].mean(1)-X[E[owner[tags==tag]]].mean(1);norm*=np.sign(np.einsum('ij,ij->i',norm,delta))[:,None];d[name+'_flux']=float(np.sum(a*np.einsum('ij,ij->i',uv[f].mean(1),norm)));d[name+'_pressure']=float(np.average(pv[f].mean(1),weights=a))
        d['dp']=d['inlet_pressure']-d['outlet_pressure'];d['outlet_flux_error_pct']=100*(d['outlet_flux']/(-d['inlet_flux'])-1)
        d['wall_model_shear_kinematic']=float(np.average(w[phys,4]**2,weights=wa[phys]));ia=facegeo(X,faces[tags==1])[0].sum();ub=-d['inlet_flux']/ia;d['wall_model_cf']=2*d['wall_model_shear_kinematic']/ub**2
        if 'section_nodes' in m:
            ids=m['section_nodes'];tri=m['section_tri'];area=m['section_area'];s=m['section_s'];axis=m['axis'];D=float(m['diameter']);U=-d['inlet_flux']/area.sum();p=np.sum(pv[ids][:,tri].mean(2)*area,axis=1)/area.sum();q=np.sum((uv@axis)[ids][:,tri].mean(2)*area,axis=1)/area.sum();sel=(s>=.4*s[-1])&(s<=.8*s[-1]);fp=2*D*(-np.polyfit(s[sel],p[sel],1)[0])/U**2;fw=8*np.sum(wa*w[:,5]*(w[:,:3]@axis))/wa.sum()/U**2;Re=U*D/nu;moody=.02
            for _ in range(50):moody=1/(-2*np.log10(2.51/(Re*np.sqrt(moody))))**2
            d.update(f_wall=float(fw),f_pressure=float(fp),moody=float(moody),Re=float(Re),whole_moody_pct=float(100*(2*D*d['dp']/(s[-1]*U**2*moody)-1)),section_flux_error_pct=float(100*np.max(abs(q/U-1))),quarter_moody_pct=(100*(2*D*(-np.diff(np.interp(np.linspace(0,s[-1],5),s,p)))/(s[-1]/4)/U**2/moody-1)).tolist(),pmean=p.tolist(),bulk=q.tolist())
            if cfg.get('pipe50_diagnostics',False):
                zface=(X[wf].mean(1)@axis)-(X[ids[0]].mean(0)@axis);quarter=np.minimum(3,np.maximum(0,np.floor(4*zface/s[-1]).astype(int)));shear=w[:,5]*(w[:,:3]@axis);fq=8*np.bincount(quarter,weights=wa*shear,minlength=4)/np.bincount(quarter,weights=wa,minlength=4)/U**2;d.update(quarter_wall_moody_pct=(100*(fq/moody-1)).tolist(),yplus_min=float(np.min(w[:,4]*wy/nu)),yplus_max=float(np.max(w[:,4]*wy/nu)),wall_friction_error_pct=float(100*(fw/moody-1)),developed_moody_pct=float(100*(fp/moody-1)))
        if ports is not None:
            d['ports']=ports.diagnostics(uv,pv,cfg.get('density',1.))
        d.update(state_audit(w,phys,wa,wn,mean,patch_ids,patch_names))
        d['a3_tau_fixed_nodes']=int(len(fixedt));d['a3_tau_free_nodes']=int(len(freet));d['a3_slip_only_nodes']=int(np.count_nonzero(np.isin(np.arange(n),wf[~phys].ravel()) & ~wall & ~inlet))
        return d
    source_iteration=0
    if not cfg.get('restart_checkpoint') and cfg.get('initialization')=='potential':
        with np.load(cfg['potential_initial_file']) as initial:
            u0=arr(initial['u'])
        if u0.shape!=(n,3) or not np.all(np.isfinite(u0)):raise ValueError('Invalid saved potential velocity')
        if not np.array_equal(u0[inlet].T,bc.reshape(3,n)[:,inlet]):raise ValueError('Potential field inlet differs from prescribed inlet')
        x[:3*n]=u0.T.ravel()
        print('FRESH START: saved iteration-zero potential velocity; p=0, uniform inlet k/omega; no converged restart',flush=True)
    if cfg.get('restart_checkpoint'):
        with np.load(cfg['restart_checkpoint']) as cp:
            if not np.array_equal(cp['X'],X) or not np.array_equal(cp['E'],E):raise ValueError('restart geometry/connectivity differs')
            if 'physical_settings' in cp:
                saved=json.loads(str(cp['physical_settings']));current={key:cfg.get(key) for key in saved}
                if saved!=current:raise ValueError(f'restart physical settings differ: {saved} vs {current}')
            u=arr(cp['u']);pv=arr(cp['p']);k=arr(cp['k']).copy();tau=arr(cp['tau']).copy();nut=arr(cp['nut']).copy();source_iteration=int(cp['it']);x=np.r_[u.T.ravel(),pv]
        if not np.array_equal(x[:3*n].reshape(3,n)[:,inlet],bc.reshape(3,n)[:,inlet]):raise ValueError('restart inlet differs')
        if not np.all(np.isfinite(np.r_[x,k,tau,nut])) or np.any(k<0) or np.any(tau<=0) or np.any(nut<0):raise ValueError('invalid restart fields')
        initial_nut_seconds=0.;print('RESTART source iteration',source_iteration,flush=True)
    else:
        nut=np.zeros(n) if laminar else native.scalar(x[:3*n],k,tau,2);initial_nut_seconds=0. if laminar else native.stats.get('nut_projection',0.)
    if laminar:
        if cfg.get('restart_checkpoint') and np.any(nut!=0):raise ValueError('Cannot restart laminar from a turbulent checkpoint')
        k[:]=0.;tau[:]=1.;nut[:]=0.
    from a4_adaptive_forces import WallForces
    from a4_adaptive import AdaptiveSampler
    adaptive=AdaptiveSampler(cfg,X,E,wf,we,wo,phys,mask,native,m) if cfg['wall_sampling']=='adaptive' else None
    mesh_order = adaptive.mesh_order if adaptive is not None else None
    if adaptive is None:
        face_map={tuple(r):j for j,r in enumerate(np.sort(wf,axis=1))}
        mesh_order=np.array([face_map[tuple(r)] for r in np.sort(m['wall_faces'],axis=1)])
    def centroid_diag(w):
        sd=np.zeros((len(wf),9));sd[phys,2:5]=wy[phys,None];sd[phys,5:9]=w[phys,6,None]
        return sd
    def wall_snapshot():
        if adaptive is not None:
            return adaptive.compute(x[:3*n].reshape(3,n).T,k,commit=False,upload=False)
        saved=native.stats.copy();bb,ff,ww=native.flow(x[:3*n],nut,k)
        st,_=wall_values(ww);st=st.copy();native.stats=saved
        return st,centroid_diag(st)
    def sampling_report(sd):
        from a4_adaptive import AdaptiveSampler as SamplerReport
        from types import SimpleNamespace
        return SamplerReport.report(SimpleNamespace(phys=phys),sd,patch_ids,patch_names,wa)
    if cfg.get("restart_checkpoint"):raise ValueError("Wall SST integration currently supports fresh starts only")
    print("INVARIANT WALL SST",cfg["wall_sampling"],"fresh start",cfg["mesh"],flush=True)
    latest_adaptive_step=-1
    latest_states=None
    latest_sampling=None
    body_forces=WallForces(m,X,E) if 'body_faces' in m and ports is None else None
    patch_forces=None
    if ports is not None:
        from patch_forces import PatchForces
        patch_forces=PatchForces(X,E,wf,patch_ids,patch_names,cfg)
    history=[];base=None;converged=False;loopstart=time.perf_counter();last_diag=None
    cycle_timings=[]
    def save_checkpoint(step):
        fields=dict(X=X,E=E,u=x[:3*n].reshape(3,n).T,p=x[3*n:],k=k,tau=1./tau,omega=tau,turbulence_model="komega_sst",nut=nut,it=source_iteration+step,source_iteration=source_iteration,residual_base=np.asarray(base),physical_settings=json.dumps({key:cfg.get(key) for key in ("nu","inlet_speed","inlet_k","inlet_tau","bf3","graddiv","supg","pspg")}))
        if latest_adaptive_step==step:st,sd=latest_states,latest_sampling
        else:st,sd=wall_snapshot()
        fields.update(wall_sampling=cfg["wall_sampling"],adaptive_wall_states=st[mesh_order],adaptive_sampling=sd[mesh_order],adaptive_lag=(adaptive.lag if adaptive is not None else st[:,4])[mesh_order])
        np.savez(out/'checkpoint.tmp.npz',**fields);(out/'checkpoint.tmp.npz').replace(out/'checkpoint.npz')
        if cfg.get('archive_checkpoints',False):
            d=out/'checkpoints';d.mkdir(exist_ok=True);tmp=d/'checkpoint.tmp.npz';np.savez(tmp,**fields);tmp.replace(d/f'it_{source_iteration+step:06d}.npz')
        (out/'history.tmp.json').write_text(json.dumps(history));(out/'history.tmp.json').replace(out/'history.json')
    def save_vtu(step):
        from vtu_output import write_vtu
        write_vtu(out/'vtu'/f'flow_{source_iteration+step:06d}.vtu',X,E,x[:3*n].reshape(3,n).T,x[3*n:],k,1./tau,nut,we,wo,wn,bf)

    def publish_history():
        (out/'history.tmp.json').write_text(json.dumps(history));(out/'history.tmp.json').replace(out/'history.json')
    if cfg.get('vtu_every',0)>0 and not cfg.get('restart_checkpoint'):save_vtu(0)
    for step in range(1,steps+1):
        cycle_start=time.perf_counter();before=native.stats.copy();native.cycle_peak=0;native.host_cycle_samples={}
        if adaptive is not None:
            t_adaptive=time.perf_counter();production_states,production_sampling=adaptive.compute(x[:3*n].reshape(3,n).T,k,commit=True);native.stats['adaptive_wall_sampling']=native.stats.get('adaptive_wall_sampling',0.)+time.perf_counter()-t_adaptive
        blocks,rhs,ws=native.flow(x[:3*n],nut,k,reduce=(uf,bc),pressure=x[3*n:] if native.g4c2 else None);w,tb=wall_values(ws)
        if adaptive is not None and not np.allclose(w,production_states,rtol=1e-12,atol=1e-13):raise RuntimeError('Native adaptive wall state parity failed')
        if step==1:
            vd=x[:3*n].reshape(3,n).T;vn=np.einsum('fja,fa->fj',vd[wf],wn);mean=vn.mean(1)-vn.sum(1)/3
            print('A3_INITIAL_NATIVE_STATE',json.dumps(state_audit(w,phys,wa,wn,mean,patch_ids,patch_names)),flush=True)
        if not laminar:tau[fixedt]=tb[fixedt]
        if native.g4c2:
            local=tuple(max(float(z),1e-14) for z in native.g4c2_norms);rm=rc=None
            if native.g4c2_audit:
                rm,rc=residual(blocks,rhs);ref=np.array([np.linalg.norm(rm),np.linalg.norm(rc)]);err=np.max(abs(ref-native.g4c2_norms)/np.maximum(ref,1e-14));print('G4C2_FROZEN_NORM_AUDIT',err,flush=True)
                if err>1e-9:raise RuntimeError('G4C2 frozen residual norm mismatch')
        else:rm,rc=residual(blocks,rhs);local=(max(np.linalg.norm(rm),1e-14),max(np.linalg.norm(rc),1e-14))
        base=local if base is None else base;scales=local if cfg['simple_normalization']=='local' else base
        uv,pv,h=native.simple(blocks,rhs,bc,uf,x[:3*n],x[3*n:],cfg,scales);y=np.r_[bc.copy(),pv];y[uf]=uv;change=float(np.linalg.norm(y-x)/max(np.linalg.norm(y),1e-30));x+=cfg.get('flow_relaxation',ur)*(y-x)
        if host_lean:
            del blocks,rhs,ws,rm,rc,w,uv,pv,y
            native.host_sample("momentum_released")
        if laminar:
            kit=tit=negk=negt=limits=0;kr=tr=kc=tc=0.
        else:
            kb=np.zeros(n);kb[inlet]=inlet_k_values[inlet];ky,kit,kr=scalar(0,kb,freek,k);negk=int(np.sum(ky<1e-12));ky=np.maximum(ky,1e-12);kc=float(np.linalg.norm(ky-k)/np.linalg.norm(k));k+=ur*(ky-k);tb0=np.zeros(n);tb0[fixedt]=tb[fixedt];ty,tit,tr=scalar(1,tb0,freet,tau);negt=int(np.sum(ty<1e-4));lo=np.maximum(1e-4,tau/2);hi=np.minimum(1e8,tau*2);limits=int(np.sum((ty[freet]<lo[freet])|(ty[freet]>hi[freet])));ty=np.clip(ty,lo,hi);ty[fixedt]=tb[fixedt];tc=float(np.linalg.norm(ty-tau)/np.linalg.norm(tau));tau+=ur*(ty-tau);nut+=ur*(native.scalar(x[:3*n],k,tau,2)-nut)
        if not np.all(np.isfinite(np.r_[x,k,tau,nut])):raise RuntimeError('nonfinite RANS')
        row=dict(it=step,simple_iterations=len(h),simple_mom=h[-1]['rm'],simple_cont=h[-1]['rc'],simple_miss=max(h[-1]['rm'],h[-1]['rc'])>=cfg['simple_rtol'],pcg=sum(v['pcg'] for v in h),pressure_misses=sum(v['miss'] for v in h),pressure_true_rtol=h[-1]['pressure'],k_iterations=kit,tau_iterations=tit,k_true_rtol=kr,tau_true_rtol=tr,scalar_misses=int(kr>cfg['scalar_rtol'])+int(tr>cfg['scalar_rtol']),flow_change=change,k_change=kc,tau_change=tc,negative_k=negk,negative_tau=negt,tau_limited=limits,start_mom=float(local[0]/base[0]),start_cont=float(local[1]/base[1]))
        row.update(turbulence_model='komega_sst',omega_iterations=tit,omega_true_rtol=tr,omega_change=tc,negative_omega=negt,omega_limited=limits)
        cycle_timings.append(dict(step=step,peak_native_buffer_bytes=native.cycle_peak,retained_flow_bytes=native.retained_flow,seconds=time.perf_counter()-cycle_start,host_samples=native.host_cycle_samples.copy(),timing={key:value-before.get(key,0) for key,value in native.stats.items()}))
        if step==steps or ((not fixed or cfg.get('fixed_run_outputs',False)) and (step==1 or step%cfg.get('report_every',10)==0 or max(change,kc,tc)<otol)):
            # Reassembly for true nonlinear residual; separately timed, not counted in production phase times.
            saved=native.stats.copy();tt=time.perf_counter()
            if adaptive is not None:
                latest_states,latest_sampling=adaptive.compute(x[:3*n].reshape(3,n).T,k,commit=False)
            latest_adaptive_step=step;bb,ff,ww=native.flow(x[:3*n],nut,k);r1,r2=residual(bb,ff);last_diag=diagnostics(ww);native_wall,_=wall_values(ww)
            if adaptive is not None:
                assert np.allclose(native_wall,latest_states,rtol=1e-12,atol=1e-13)
            else:
                latest_states=native_wall.copy();latest_sampling=centroid_diag(latest_states)
            last_diag['adaptive_sampling']=sampling_report(latest_sampling);last_diag['wall_sampling']=cfg['wall_sampling']
            R=(bb[0]@x[:3*n]+bb[3]@x[3*n:]-ff).reshape(3,n);rho=cfg.get('density',1.);last_diag.update(a3_inlet_residual_N=(rho*R[:,inlet].sum(1)).tolist(),a3_free_residual_sum_N=(rho*R[:,~inlet].sum(1)).tolist(),a3_all_residual_sum_N=(rho*R.sum(1)).tolist());row.update(last_diag,nonlinear_mom=float(np.linalg.norm(r1)/base[0]),nonlinear_cont=float(np.linalg.norm(r2)/base[1]));native.stats=saved;native.record('diagnostics',tt);del bb,ff,ww
            print(f'{mode} outer={step} simple={len(h)} global_mom={row["nonlinear_mom"]:.3e} global_cont={row["nonlinear_cont"]:.3e} dP={last_diag["dp"]:.7g} y+={last_diag["yp"]:.3f}',flush=True)
        if 'nonlinear_mom' in row:
            row['nonlinear_mom_abs']=row['nonlinear_mom']*base[0];row['nonlinear_cont_abs']=row['nonlinear_cont']*base[1]
        timings=cycle_timings[-1]['timing'];row.update(production_seconds=cycle_timings[-1]['seconds'],timing=timings,amg_rebuilt=bool(timings.get('pmis_initial_build',0)>0),amg_build_seconds=timings.get('pmis_initial_build',0),amg_reuse_seconds=timings.get('pmis_fine_refresh',0),diagnostic_seconds=native.stats.get('diagnostics',0)-before.get('diagnostics',0),full_momentum_predictor_relative=h[-1]['predictor'])
        if laminar and 'cylinder_faces' in m and (step==1 or step==steps or step%cfg.get('force_every',20)==0):
            from a2_forces import collect
            tt_force=time.perf_counter();force,_,_=collect(cfg,m,X,E,x[:3*n].reshape(3,n).T,x[3*n:],nut)
            row.update(force);row['force_diagnostic_seconds']=time.perf_counter()-tt_force
            print(f'A2 it={step} CD_reaction={row["cd_reaction"]:.8g} CD_direct={row["cd_direct"]:.8g} CL_reaction={row["cl_reaction"]:.8g} CL_direct={row["cl_direct"]:.8g}',flush=True)
        if body_forces is not None and (step==1 or step==steps or step%cfg.get('force_every',20)==0):
            tforce=time.perf_counter()
            if latest_adaptive_step!=step:
                latest_states,latest_sampling=wall_snapshot();latest_adaptive_step=step
            row.update(body_forces.evaluate(cfg,x[:3*n].reshape(3,n).T,x[3*n:],nut,states=latest_states[mesh_order]));row['adaptive_sampling']=sampling_report(latest_sampling);print('A4_ADAPTIVE_SAMPLING',json.dumps(row['adaptive_sampling']['all_physical']),flush=True);row['force_diagnostic_seconds']=time.perf_counter()-tforce
            print(f'A4 it={source_iteration+step} CD_reaction={row["cd_reaction"]:.8g} CD_direct={row["cd_direct"]:.8g} CL_reaction={row["cl_reaction"]:.8g} CL_direct={row["cl_direct"]:.8g}',flush=True)
        if patch_forces is not None and (step==1 or step==steps or step%cfg.get('force_every',20)==0):
            tforce=time.perf_counter()
            if latest_adaptive_step!=step:
                latest_states,latest_sampling=wall_snapshot();latest_adaptive_step=step
            row['wall_patches']=patch_forces.evaluate(cfg,x[:3*n].reshape(3,n).T,x[3*n:],nut,latest_states,latest_sampling)
            row['adaptive_sampling']=sampling_report(latest_sampling)
            row['force_diagnostic_seconds']=time.perf_counter()-tforce
            print('PATCH_FORCES',step,json.dumps(row['wall_patches']),flush=True)
        history.append(row);publish_history()
        if cfg.get('backend')=='gpu':print(f'AMG it={step} rebuilt={int(row["amg_rebuilt"])} build_s={row["amg_build_seconds"]:.6f} reuse_s={row["amg_reuse_seconds"]:.6f} PCG={row["pcg"]} pressure_rel={row["pressure_true_rtol"]:.4e} k/omega={kit}/{tit} prod_s={row["production_seconds"]:.4f}',flush=True)
        if cfg.get('vtu_every',0)>0 and step%cfg['vtu_every']==0:save_vtu(step)
        if not fixed and step>=20 and max(change,kc,tc)<otol and (gtol is None or max(row['nonlinear_mom'],row['nonlinear_cont'])<=gtol):converged=True;break
        if (not fixed or cfg.get('fixed_run_outputs',False)) and cfg.get('checkpoint_every',0)>0 and step%cfg['checkpoint_every']==0:
            save_checkpoint(step)
            if cfg.get('pipe50_diagnostics',False) and 'f_wall' in row:
                print(f'MOODY it={step} wall={row["wall_friction_error_pct"]:+.3f}% whole={row["whole_moody_pct"]:+.3f}% slope={row["developed_moody_pct"]:+.3f}% flux={row["outlet_flux_error_pct"]:+.3e}% pcg={row["pcg"]} k/omega={kit}/{tit} prod_s={cycle_timings[-1]["seconds"]:.4f}',flush=True)
    native.host_sample("pre_output");loop_seconds=time.perf_counter()-loopstart;d=dict(backend=cfg['backend'],mode=mode,tets=ne,nodes=n,steps=step,converged=converged,fixed_iterations=fixed,total_simple=sum(r['simple_iterations'] for r in history),total_pcg=sum(r['pcg'] for r in history),inner_misses=sum(r['simple_miss'] for r in history),pressure_misses=sum(r['pressure_misses'] for r in history),scalar_misses=sum(r['scalar_misses'] for r in history),negative_candidates=sum(r['negative_k']+r['negative_tau'] for r in history),amg_levels=native.pmis_levels if native.pmis_active else [a.shape[0] for a in native.amg.A],amg_backend=cfg.get("amg_backend","legacy"),amg_smoother=cfg.get("amg_smoother","legacy"),pmis_retained_bytes=native.pmis_retained,pmis_complexity=native.pmis_complexity,final_mom_rtol=row['nonlinear_mom'],final_cont_rtol=row['nonlinear_cont'],mesh_seconds=mesh_seconds,wall_distance_seconds=distance_seconds,pattern_seconds=pattern_seconds,loop_seconds=loop_seconds,initial_nut_seconds=initial_nut_seconds,seconds=time.perf_counter()-start,timing=native.stats,cycle_timings=cycle_timings,optimized_quadrature=optimized,amg_refresh=native.amg_refresh,peak_native_buffer_bytes=native.peak,retained_flow_bytes=native.retained_flow,compact_segregated=compact,persistent_flow=native.persistent,fast_interior=native.fast_interior,compact_walls=native.advanced,phase_peak_bytes=native.phase_peak,host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**wall_info,**last_diag)
    d.update(source_iteration=source_iteration,bf3_lowrank=cfg.get('bf3_lowrank',False),g4d1=cfg.get("g4d1",False),audit_g4d1=cfg.get("audit_g4d1",False),scalar_rtol=cfg["scalar_rtol"],scalar_maxiter=cfg["scalar_maxiter"],g4c2=cfg.get("g4c2",False),g4c_schur=cfg.get("g4c_schur",False),audit_g4c=cfg.get("audit_g4c",False),g4b_backend=cfg.get("g4b_backend","host"),audit_g4b=cfg.get("audit_g4b",False),nodal_block_backend=cfg.get('nodal_block_backend','host'),audit_nodal_blocks=cfg.get('audit_nodal_blocks',False),host_threads_actual=native.host_ops.actual if native.host_ops else 0,host_lean=host_lean,host_setup_samples=host_setup,host_phase_samples=native.host_samples)
    save_checkpoint(step);
    if cfg.get('vtu_every',0)>0 and step%cfg['vtu_every']!=0:save_vtu(step)
    (out/'result.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2));return 0 if fixed or converged else 3
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--backend',choices=['cpu','gpu']);a=p.parse_args();cfg=json.loads(pathlib.Path(a.case).read_text());
    if a.backend:cfg['backend']=a.backend;cfg['output']+='_'+a.backend
    sys.exit(run(cfg))
