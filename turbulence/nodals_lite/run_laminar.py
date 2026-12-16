"""Steady constant-property P1/P1 laminar mode; reuse published Native/SIMPLE ABI."""
import argparse, json, os, pathlib, sys, time
import numpy as np
from datetime import datetime


def atomic_json(path,data):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(data,indent=2,allow_nan=False));p.replace(path)


def facegeo(X,F):
    a,b,c=X[F].transpose(1,0,2);cross=np.cross(b-a,c-a);norm=np.linalg.norm(cross,axis=1)
    if np.any(norm<=0):raise ValueError('degenerate boundary face')
    return norm/2,cross/norm[:,None]


def weighted(a,x):return np.sum(a*x)/a.sum()


def prepare(cfg):
    with np.load(cfg['mesh']) as m: data={k:m[k] for k in m.files}
    X=np.ascontiguousarray(data['X'],dtype=np.float64);E=np.ascontiguousarray(data['E'],dtype=np.int32).copy()
    n=len(X);J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);det=np.linalg.det(J)
    if np.any(abs(det)<=0):raise ValueError('degenerate tetrahedron')
    neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    W,I,O=[np.asarray(data[k],np.int32) for k in ('wall_faces','inlet_faces','outlet_faces')]
    # Check complete, disjoint exterior tagging, and identify wall-adjacent cells.
    from mesh_input import boundary
    F,owner,opp=boundary(E);allfaces=np.concatenate([W,I,O]);key=lambda a:np.ascontiguousarray(np.sort(a,axis=1)).view(np.dtype([('a','i4'),('b','i4'),('c','i4')])).ravel()
    fk=key(F);order=np.argsort(fk);sortedkey=fk[order];fk2=key(allfaces);ix=np.searchsorted(sortedkey,fk2)
    if len(ix)!=len(F) or len(np.unique(ix))!=len(F) or np.any(ix>=len(F)) or not np.all(sortedkey[ix]==fk2):raise ValueError('boundary tags must cover exterior exactly once')
    wo=owner[order[ix[:len(W)]]]
    wa,wn=facegeo(X,W);delta=X[W].mean(1)-X[E[wo]].mean(1);wn*=np.sign(np.einsum('ij,ij->i',wn,delta))[:,None]
    ia,_=facegeo(X,I);oa,_=facegeo(X,O)
    ci=np.average(X[I].mean(1),axis=0,weights=ia);co=np.average(X[O].mean(1),axis=0,weights=oa)
    L=np.linalg.norm(co-ci);axis=(co-ci)/L
    D=float(cfg.get('diameter',data.get('diameter',2*np.max(np.linalg.norm(X[W.ravel()]-ci-np.outer((X[W.ravel()]-ci)@axis,axis),axis=1)))))
    z=(X-ci)@axis;r=np.linalg.norm(X-ci-z[:,None]*axis,axis=1)
    if D<=0 or L<=0 or max(abs(z[I.ravel()]).max(),abs(z[O.ravel()]-L).max())>1e-7*D:raise ValueError('requires planar straight-pipe ends')
    if np.max(abs(r[W.ravel()]-D/2))>1e-5*D:raise ValueError('wall radius disagrees with diameter; check mesh diameter and axis')
    wall=np.zeros(n,bool);wall[W.ravel()]=True;inlet=np.zeros(n,bool);inlet[I.ravel()]=True
    fixed=wall|inlet;free=np.flatnonzero(~fixed);uf=np.concatenate([free+i*n for i in range(3)])
    nu=float(cfg['nu']);Re=float(cfg['Re']);rho=float(cfg.get('density',1.));U=Re*nu/D
    if min(nu,Re,rho)<=0:raise ValueError('positive nu, Re, density required')
    vpar=2*U*np.maximum(0,1-(2*r/D)**2);vpar[wall]=0
    vpar*=U*ia.sum()/np.sum(ia*vpar[I].mean(1))
    profile=cfg.get('inlet_profile','parabolic');bc=np.zeros((n,3))
    if profile=='parabolic':bc[inlet]=vpar[inlet,None]*axis
    elif profile=='plug':bc[inlet]=U*axis
    elif profile=='mesh_p1':bc[inlet]=data['inlet_velocity'][inlet]
    else:raise ValueError('inlet_profile: parabolic, plug, mesh_p1')
    bc[wall]=0
    flux=lambda u,F,a:float(np.sum(a*(u[F].mean(1)@axis)))
    q=flux(bc,I,ia)
    if q<=0:raise ValueError('nonpositive prescribed inlet flux')
    bc*=U*ia.sum()/q
    initial=cfg.get('initialization','parabolic')
    if initial=='parabolic':u=vpar[:,None]*axis
    elif initial=='zero':u=np.zeros_like(X)
    else:raise ValueError('initialization: parabolic or zero')
    # Do not initialize pressure with the analytical pressure solution.
    u[fixed]=bc[fixed];p=np.zeros(n)
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);V=np.linalg.det(J)/6
    grad=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J))
    return dict(X=X,E=E,W=W,I=I,O=O,wo=wo,wa=wa,wn=wn,ia=ia,oa=oa,axis=axis,L=L,D=D,z=z,r=r,wall=wall,inlet=inlet,fixed=fixed,uf=uf,nu=nu,Re=Re,rho=rho,U=U,bc=bc,u=u,p=p,V=V,grad=grad,data=data,flux=flux)


def diagnostics(g,u,p):
    X,E,W,I,O,ia,oa,axis,L,D,z,r,nu,rho,U,V,grad=[g[k] for k in ('X','E','W','I','O','ia','oa','axis','L','D','z','r','nu','rho','U','V','grad')]
    qin=g['flux'](u,I,ia);qout=g['flux'](u,O,oa);ub=qin/ia.sum();Re=ub*D/nu
    dp0=32*nu*ub*L/D**2;pin=weighted(ia,p[I].mean(1));pout=weighted(oa,p[O].mean(1));dp=pin-pout
    # Area-integrated section data, when provided by the original extruded mesh.
    m=g['data'];sections={}
    if all(k in m for k in ('section_nodes','section_tri','section_area','section_s')):
        ids=m['section_nodes'];tri=m['section_tri'];area=m['section_area'];s=np.asarray(m['section_s'],float)
        pm=np.sum(p[ids][:,tri].mean(2)*area,axis=1)/area.sum();bulk=np.sum((u@axis)[ids][:,tri].mean(2)*area,axis=1)/area.sum()
        sel=(s>=s[0]+.4*(s[-1]-s[0]))&(s<=s[0]+.8*(s[-1]-s[0]))
        sections=dict(section_s=s.tolist(),pmean=pm.tolist(),bulk=bulk.tolist(),section_flux_error_pct=float(100*np.max(abs(bulk/ub-1))))
        if np.count_nonzero(sel)>=2 and np.isclose(np.ptp(s),L,rtol=1e-6):slope=-np.polyfit(s[sel],pm[sel],1)[0]
        else:slope=None
    else:slope=None
    # Positive symmetric degree-five tetra rule: integrates the squared
    # difference between a P1 velocity and the quadratic reference exactly.
    from itertools import permutations
    N=[];qw=[]
    for a,b,weight in ((.7217942490673264,.0927352503108912,.07349304311636195),(.0673422422100982,.3108859192633006,.11268792571801585)):
        N.extend(sorted(set(permutations((a,b,b,b)))));qw.extend([weight]*4)
    N.extend(sorted(set(permutations((.45449629587435035,.45449629587435035,.04550370412564965,.04550370412564965)))));qw.extend([.04254602077708147]*6)
    N=np.array(N);qw=np.array(qw)
    select=(z[E].mean(1)>=.4*L)&(z[E].mean(1)<=.8*L);e=E[select];w=V[select,None]*qw[None,:]
    if not len(e):raise ValueError('mesh has no cells in 40–80% developed region')
    xx=np.einsum('qi,eid->eqd',N,X[e]);zz=np.einsum('qi,ei->eq',N,z[e]);ci=np.average(X[I].mean(1),axis=0,weights=ia)
    rr=np.linalg.norm(xx-ci-zz[:,:,None]*axis,axis=2);ue=2*ub*(1-(2*rr/D)**2)
    uq=np.einsum('qi,eid->eqd',N,u[e]);ax=uq@axis
    err=np.sqrt(np.sum(w*(ax-ue)**2)/np.sum(w*ue**2));cross=np.sqrt(np.sum(w*np.sum((uq-ax[:,:,None]*axis)**2,axis=2))/np.sum(w*ue**2))
    # Fallback pressure fit uses volume-weighted quadrature in the interior.
    if slope is None:
        pq=np.einsum('qi,ei->eq',N,p[e]);den=np.sum(np.broadcast_to(w,zz.shape));zm=np.sum(w*zz)/den;pm=np.sum(w*pq)/den
        slope=-np.sum(w*(zz-zm)*(pq-pm))/np.sum(w*(zz-zm)**2)
    gu=np.einsum('eia,eib->eab',u[E],grad);div=np.trace(gu,axis1=1,axis2=2)
    gw=gu[g['wo']];stress=nu*(gw+gw.transpose(0,2,1)-2/3*np.trace(gw,axis1=1,axis2=2)[:,None,None]*np.eye(3));traction=np.einsum('eij,ej->ei',stress,g['wn']);wall_shear=-weighted(g['wa'],traction@axis)
    f=2*D*dp/(L*ub**2);fs=2*D*slope/ub**2;fw=8*wall_shear/ub**2;ref=64/Re
    return dict(dp_kinematic=float(dp),dp_Pa=float(rho*dp),dp_HP_kinematic=float(dp0),dp_HP_Pa=float(rho*dp0),dp_error_pct=float(100*(dp/dp0-1)),slope_error_pct=float(100*(slope/(dp0/L)-1)),f_D=float(f),f_slope=float(fs),f_wall_direct=float(fw),f_HP=float(ref),wall_error_pct=float(100*(fw/ref-1)),profile_L2_pct=float(100*err),crossflow_L2_pct=float(100*cross),Q_in=float(qin),Q_out=float(qout),flux_error_pct=float(100*(qout/qin-1)),bulk_velocity=float(ub),Re=float(Re),div_rms=float(np.sqrt(np.sum(V*div**2)/V.sum())),**sections)


def write_vtu(path,X,E,u,p,rho):
    import base64,struct,xml.etree.ElementTree as ET
    path.parent.mkdir(parents=True,exist_ok=True);root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian',header_type='UInt32');piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(X)),NumberOfCells=str(len(E)))
    def add(parent,name,v,typ='Float64'):
        v=np.ascontiguousarray(v,dtype={'Float64':'<f8','Int32':'<i4','UInt8':'u1'}[typ]);raw=v.tobytes();d=ET.SubElement(parent,'DataArray',Name=name,type=typ,NumberOfComponents=str(v.shape[1] if v.ndim==2 else 1),format='binary');d.text=base64.b64encode(struct.pack('<I',len(raw))+raw).decode()
    pt=ET.SubElement(piece,'PointData',Vectors='U',Scalars='p_Pa');add(pt,'U',u);add(pt,'p_kinematic',p);add(pt,'p_Pa',rho*p);add(ET.SubElement(piece,'Points'),'Points',X);cells=ET.SubElement(piece,'Cells');add(cells,'connectivity',E.ravel(),'Int32');add(cells,'offsets',4*np.arange(1,len(E)+1),'Int32');add(cells,'types',np.full(len(E),10),'UInt8');ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)


def direct_frozen(blocks,rhs,bc,uf,n):
    """Independent linear reference for the exact native frozen matrices."""
    from scipy.sparse import bmat
    from scipy.sparse.linalg import splu
    A,B,D,G,C=blocks
    H=bmat([[A[uf][:,uf],G[uf,:]],[D[:,uf],-C]],format='csc')
    b=np.r_[(rhs-A@bc)[uf],-D@bc]
    lu=splu(H,permc_spec='COLAMD');y=lu.solve(b)
    res=H@y-b
    scale=max(np.linalg.norm(b),np.linalg.norm(H@y),1e-30)
    rel=float(np.linalg.norm(res)/scale)
    if not np.isfinite(y).all() or rel>1e-7:
        raise RuntimeError(f'LU frozen residual {rel:.3e} — inspect assembly or conditioning')
    return y[:len(uf)],y[len(uf):],rel


def run(cfg):
    from native import Native,ElementParams
    from formulation import formulation_mode,formulation_settings
    # Use the published ABI, never wall_sst's separate native ABI.
    if cfg.get('bf3',False) or cfg.get('wall_sampling','none')!='none':raise ValueError('laminar no-slip mode requires bf3=false, wall_sampling=none')
    os.environ['NODALS_BF3_MOMENTS']='full32' # compiled variant; BF3 is disabled entirely
    g=prepare(cfg);X,E=g['X'],g['E'];n=len(X);uf=g['uf'];bc=np.ascontiguousarray(g['bc'].T.ravel());u=np.ascontiguousarray(g['u'].T.ravel());p=g['p'];zero=np.zeros(n)
    form=formulation_mode(cfg);print('FORMULATION',formulation_settings(cfg),flush=True)
    out=pathlib.Path(str(cfg['output'])+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);atomic_json(out/'case.json',cfg)
    # Zero mask means no native wall traction / wall-law calls. Molecular momentum only.
    # Keep the L01 baseline as the default for old cases. The optimized path
    # uses the published full coupled P1 moments and pressure caches, no wall list.
    optimized=cfg.get('optimized_quadrature',False)
    fast=int(cfg.get('fast_interior',0))
    native=Native(X,E,np.zeros(len(E),np.int32),ElementParams(g['nu'],cfg['graddiv'],cfg['supg'],cfg['pspg'],0,form),cfg['backend'],zero,optimized=optimized,fast_interior=fast,amg_refresh=cfg.get('amg_refresh','cached'),host_lean=True,host_threads=cfg.get('host_threads',0))
    print('LAMINAR ASSEMBLY',dict(optimized_quadrature=optimized,fast_interior=fast,pressure_cache_p1=cfg.get('pressure_cache_p1',False),pressure_cache_p2=cfg.get('pressure_cache_p2',False)),flush=True)
    print(f'LAMINAR nodes={n} tets={len(E)} Re={g["Re"]:g} Ub={g["U"]:.8g} L/D={g["L"]/g["D"]:.6g} expected_dp_Pa={g["rho"]*32*g["nu"]*g["U"]*g["L"]/g["D"]**2:.8g}\nOUTPUT {out}',flush=True)
    def residual(blocks,rhs,u,p):
        A,B,D,G,C=blocks;return np.linalg.norm((rhs-A@u-G@p)[uf]),np.linalg.norm(D@u-C@p)
    def assemble(u):
        b,f,_=native.flow(u,zero,zero);return b,f
    def save(step):
        tmp=out/'checkpoint.tmp.npz';np.savez(tmp,X=X,E=E,u=u.reshape(3,n).T,p=p,nut=zero,it=step,flow_model='laminar',density=g['rho']);tmp.replace(out/'checkpoint.npz');atomic_json(out/'history.json',history)
    fixed_idx=np.concatenate([np.flatnonzero(g['fixed'])+i*n for i in range(3)])
    linear_solver=cfg.get('linear_solver','simple')
    if linear_solver not in ('simple','direct_lu'):raise ValueError('linear_solver must be simple or direct_lu')
    history=[];base=None;converged=False;diverged=False;start=time.perf_counter();blocks,rhs=assemble(u)
    if not all(np.isfinite(a.data).all() for a in blocks) or not np.isfinite(rhs).all():raise RuntimeError('initial native assembly contains nonfinite values')
    if np.max(abs(rhs))>1e-14:raise RuntimeError('unexpected explicit momentum forcing in unforced laminar pipe')
    print('Initial native assembly: finite matrices, zero explicit forcing, zero turbulence, no wall model',flush=True)
    # Compare the integrated moment path with the general four-point path,
    # not the old 27-point rule. Same static matrices, same initial field.
    # No separate smoke run, and excluded from production cycle timings.
    if cfg.get('audit_fast_assembly',False) and optimized is True and fast>=2:
        native.fast_interior=0
        try: reference,ref_rhs=assemble(u)
        finally: native.fast_interior=fast
        errors={}
        for name,a,b in zip(('A','B','D','G','C'),blocks,reference):
            if not (np.array_equal(a.indptr,b.indptr) and np.array_equal(a.indices,b.indices)):
                raise RuntimeError('P1 moment audit graph mismatch: '+name)
            errors[name]=float(np.linalg.norm(a.data-b.data)/max(np.linalg.norm(b.data),1e-30))
        errors['rhs_abs']=float(np.linalg.norm(rhs-ref_rhs))
        atomic_json(out/'assembly_audit.json',errors)
        print('P1 MOMENT PARITY (same 4-point rule)',errors,flush=True)
        del reference,ref_rhs
        if max(errors.values())>cfg.get('audit_fast_tolerance',1e-10):
            raise RuntimeError('P1 moment parity failure; inspect assembly_audit.json')

    for step in range(1,int(cfg['outer_maxiter'])+1):
        t=time.perf_counter();before_stats=native.stats.copy();rm,rc=residual(blocks,rhs,u,p)
        if base is None:
            # Avoid dividing by a near-zero initial continuity residual of a parabolic field.
            A,B,D,G,C=blocks;scale_u=np.full(3*n,g['U']);scale_p=np.full(n,32*g['nu']*g['U']*g['L']/g['D']**2)
            base=(max(rm,1e-3*np.linalg.norm((abs(A)@scale_u)[uf]),1e-30),max(rc,1e-3*np.linalg.norm(abs(D)@scale_u+abs(C)@scale_p),1e-30))
        if linear_solver=='direct_lu':
            uv,pv,lu_rel=direct_frozen(blocks,rhs,bc,uf,n)
            h=[dict(pcg=0,pressure=0.)]
        else:
            uv,pv,h=native.simple(blocks,rhs,bc,uf,u,p,cfg,base)
            lu_rel=None
        candidate=bc.copy();candidate[uf]=uv
        frozen_rm,frozen_rc=residual(blocks,rhs,candidate,pv)
        predictor_rtol=h[-1].get('predictor')
        candidate_speed_ratio=float(np.max(np.linalg.norm(candidate.reshape(3,n).T,axis=1))/g['U'])
        un=bc.copy();un[uf]=uv;relax=cfg.get('flow_relaxation',.9);change=np.linalg.norm(un-u)/max(np.linalg.norm(un),1e-30);u+=relax*(un-u);p+=relax*(pv-p);u[fixed_idx]=bc[fixed_idx]
        if not np.isfinite(u).all() or not np.isfinite(p).all():raise RuntimeError('nonfinite laminar solution')
        # Reassemble at updated field and carry matrices into next step.
        del blocks,rhs;blocks,rhs=assemble(u);rm,rc=residual(blocks,rhs,u,p);cycle=time.perf_counter()-t
        row=dict(it=step,nonlinear_mom=float(rm/base[0]),nonlinear_cont=float(rc/base[1]),momentum_abs=float(rm),continuity_abs=float(rc),flow_change=float(change),pcg=int(sum(x['pcg'] for x in h)),pressure_true_rtol=float(h[-1]['pressure']),cycle_s=float(cycle),frozen_mom=float(frozen_rm/base[0]),frozen_cont=float(frozen_rc/base[1]),candidate_speed_ratio=candidate_speed_ratio,predictor_rtol=predictor_rtol,lu_frozen_rtol=lu_rel,linear_solver=linear_solver)
        # Native stats contain both durations and counters. Save only disjoint
        # top-level time groups plus selected substage timings (not additive).
        timing_keys=('flow_assembly','static_flow_add','schur_and_bc_setup','simple_native_total','amg_host_setup','simple_iterations','g5_bulk_kernel','flow_native_kernel','host_free_bc','host_schur_stage')
        row['timing_s']={k:float(native.stats.get(k,0.)-before_stats.get(k,0.)) for k in timing_keys}
        row['cache_counters']={k:int(native.stats[k]) for k in ('pressure_p1_builds','pressure_p1_hits','pressure_p2_builds','pressure_p2_hits') if k in native.stats}
        conv=step>=5 and max(row['nonlinear_mom'],row['nonlinear_cont'])<=cfg['global_rtol'] and change<=cfg['outer_rtol']
        # Keep early iterates visible; stop runaway solutions rather than waiting for NaN.
        diverged=(max(row['nonlinear_mom'],row['nonlinear_cont'])>cfg.get('divergence_residual_limit',1e4) or candidate_speed_ratio>cfg.get('divergence_speed_ratio',20.))
        report=step<=10 or step%cfg['report_every']==0 or step==cfg['outer_maxiter'] or conv or diverged
        if report:
            d=diagnostics(g,u.reshape(3,n).T,p);row.update({k:v for k,v in d.items() if not isinstance(v,list)})
            print(f'it={step:4d} mom={row["nonlinear_mom"]:.3e} cont={row["nonlinear_cont"]:.3e} dP={d["dp_Pa"]:.8g} Pa whole={d["dp_error_pct"]:+.3f}% slope={d["slope_error_pct"]:+.3f}% profileL2={d["profile_L2_pct"]:.3f}% flux={d["flux_error_pct"]:+.3e}% PCG={row["pcg"]} {cycle:.3f}s',flush=True)
            print(f'  frozen mom={row["frozen_mom"]:.3e} cont={row["frozen_cont"]:.3e} predictor={predictor_rtol} Schur_rtol={row["pressure_true_rtol"]:.3e} LU_rtol={lu_rel} max_candidate_U/Ub={candidate_speed_ratio:.3g}',flush=True)
        history.append(row)
        if report:atomic_json(out/'history.json',history)
        if step%cfg.get('checkpoint_every',50)==0:save(step)
        if cfg.get('vtu_every',0)>0 and step%cfg['vtu_every']==0:write_vtu(out/'vtu'/f'flow_{step:06d}.vtu',X,E,u.reshape(3,n).T,p,g['rho'])
        if diverged:
            print('STOP: divergence guard; saving final diagnostic fields',flush=True);break
        if conv and not cfg.get('fixed_iterations',False):converged=True;break
    d=diagnostics(g,u.reshape(3,n).T,p);d.update(it=step,nodes=n,tets=len(E),converged=bool((converged or conv) and not diverged),diverged=bool(diverged),linear_solver=linear_solver,seconds=time.perf_counter()-start,nonlinear_mom=row['nonlinear_mom'],nonlinear_cont=row['nonlinear_cont'],wall_speed_max=float(np.max(np.linalg.norm(u.reshape(3,n).T[g['wall']],axis=1))),nut_max=0.0)
    save(step);atomic_json(out/'result.json',d);write_vtu(out/'vtu'/f'flow_{step:06d}.vtu',X,E,u.reshape(3,n).T,p,g['rho']);print('FINAL',json.dumps({k:v for k,v in d.items() if not isinstance(v,list)},indent=2),flush=True)
    return 0 if not diverged and (converged or conv or cfg.get('fixed_iterations',False)) else 3

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');c=a.parse_args();sys.exit(run(json.loads(pathlib.Path(c.case).read_text())))
