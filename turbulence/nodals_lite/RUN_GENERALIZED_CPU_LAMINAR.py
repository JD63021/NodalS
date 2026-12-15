#!/usr/bin/env python3
"""Single-region invariant P1/P1 laminar SIMPLE on isolated OpenMP libraries."""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'generalized_cpu'))
from laminar_boundary import prepare_laminar,laminar_wall_forces
from formulation import formulation_mode


def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def run(cfg):
    from native import Native,ElementParams
    if cfg.get('backend')!='cpu' or cfg.get('flow_model')!='laminar' or cfg.get('bf3',False) or cfg.get('wall_sampling','none')!='none':
        raise ValueError('Laminar CPU requires strong no-slip, no BF3 and no wall sampling')
    if cfg.get('restart_checkpoint') or cfg.get('g4c2') or cfg.get('g4d1') or cfg.get('compact_segregated') or cfg.get('g4b_backend','host')!='host':
        raise ValueError('Fresh full-coupled CPU route only')
    form=formulation_mode(cfg)
    if form!=0:raise ValueError('Invariant Bazilevs formulation required')
    os.environ['NODALS_BF3_MOMENTS']='full32_wall_split'
    with np.load(cfg['mesh']) as m:g=prepare_laminar(cfg,m)
    X,E=g['X'],g['E'];n=len(X);uf=g['uf'];bc=np.ascontiguousarray(g['bc'].T.ravel());u=bc.copy();p=np.zeros(n);zero=np.zeros(n)
    rho=float(cfg.get('density',1.));nu=float(cfg['nu'])
    if min(rho,nu)<=0:raise ValueError('Positive density and viscosity required')
    load=g['ports'].pressure_rhs(rho)
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True);atomic(out/'case.json',cfg)
    native=Native(X,E,np.zeros(len(E),np.int32),ElementParams(nu,cfg['graddiv'],cfg['supg'],cfg['pspg'],0,form),'cpu',zero,optimized=True,fast_interior=2,amg_refresh=cfg.get('amg_refresh','cached'),host_lean=True,host_threads=cfg.get('host_threads',1))
    def assemble(U):
        b,f,_=native.flow(U,zero,zero);return b,f+load
    def residual(b,f,U,P):
        A,B,D,G,C=b;return float(np.linalg.norm((f-A@U-G@P)[uf])),float(np.linalg.norm(D@U-C@P))
    history=[];base=None;converged=False;start=time.perf_counter();blocks,rhs=assemble(u)
    from pressure_audit import check_pressure_shift
    check_pressure_shift(blocks,uf,g['ports'],cfg,out)
    for step in range(1,int(cfg['outer_maxiter'])+1):
        t=time.perf_counter();rm,rc=residual(blocks,rhs,u,p)
        if base is None:
            A,B,D,G,C=blocks;us=max(np.linalg.norm(g['bc'],axis=1).max(),1e-12)
            base=(max(rm,1e-3*np.linalg.norm((abs(A)@np.full(3*n,us))[uf]),1e-30),max(rc,1e-3*np.linalg.norm(abs(D)@np.full(3*n,us)),1e-30))
        uv,pv,h=native.simple(blocks,rhs,bc,uf,u,p,cfg,base)
        target=bc.copy();target[uf]=uv
        change=max(np.linalg.norm(target-u)/max(np.linalg.norm(target),1e-30),np.linalg.norm(pv-p)/max(np.linalg.norm(pv),1e-30))
        ur=float(cfg.get('flow_relaxation',.7));u+=ur*(target-u);p+=ur*(pv-p);u[np.setdiff1d(np.arange(3*n),uf)]=bc[np.setdiff1d(np.arange(3*n),uf)]
        if not np.isfinite(u).all() or not np.isfinite(p).all():raise RuntimeError('Nonfinite laminar solution')
        blocks,rhs=assemble(u);rm,rc=residual(blocks,rhs,u,p)
        row=dict(it=step,nonlinear_mom=rm/base[0],nonlinear_cont=rc/base[1],nonlinear_mom_abs=rm,nonlinear_cont_abs=rc,flow_change=float(change),pressure_true_rtol=float(h[-1]['pressure']),full_momentum_predictor_relative=float(h[-1]['predictor']),pcg=sum(x['pcg'] for x in h),production_seconds=time.perf_counter()-t)
        conv=step>=5 and max(row['nonlinear_mom'],row['nonlinear_cont'])<=float(cfg['global_rtol']) and change<=float(cfg['outer_rtol'])
        U=u.reshape(3,n).T
        if step==1 or step%cfg.get('report_every',10)==0 or conv or step==cfg['outer_maxiter']:
            ports=g['ports'].diagnostics(U,p,rho);qin=-sum(ports[k]['flow_m3_s'] for k in g['ports'].inlets);qout=sum(ports[k]['flow_m3_s'] for k in g['ports'].outlets)
            # Report area-weighted mean pressure drop consistently with RANS.
            means=[]
            for group in (g['ports'].inlets,g['ports'].outlets):
                area=np.array([g['ports'].groups[k][1].sum() for k in group]);means.append(float(np.average([ports[k]['pressure_Pa'] for k in group],weights=area)))
            row.update(ports=ports,dp=(means[0]-means[1])/rho,outlet_flux_error_pct=100*(qout/qin-1) if qin>0 else 0.)
            print('LAMINAR',step,'mom',row['nonlinear_mom'],'cont',row['nonlinear_cont'],'dp_Pa',means[0]-means[1],'flux%',row['outlet_flux_error_pct'],flush=True)
        if step==1 or step%cfg.get('force_every',20)==0 or conv or step==cfg['outer_maxiter']:
            row['wall_patches']=laminar_wall_forces(cfg,g,U,p)
        history.append(row);atomic(out/'history.json',history)
        if max(row['nonlinear_mom'],row['nonlinear_cont'])>cfg.get('divergence_residual_limit',1e4):break
        if conv and not cfg.get('fixed_iterations',False):converged=True;break
    np.savez(out/'checkpoint.tmp.npz',X=X,E=E,u=u.reshape(3,n).T,p=p,nut=zero,it=step);(out/'checkpoint.tmp.npz').replace(out/'checkpoint.npz')
    from laminar_vtu import write_vtu
    write_vtu(out/'vtu'/f'flow_{step:06d}.vtu',X,E,u.reshape(3,n).T,p,rho)
    result=dict(history[-1],converged=converged,steps=step,nodes=n,tets=len(E),seconds=time.perf_counter()-start)
    atomic(out/'result.json',result)
    return 0 if converged else 3
