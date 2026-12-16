#!/usr/bin/env python3
"""T4: frozen SST, P1 conservative temperature, centroid resistance wall flux.
Requires the installed T1 and T3 modules. No flow or native code changes.
"""
import argparse, json, time
from pathlib import Path as P
from datetime import datetime
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from run_temperature import facegeom, sections, write_vtu, gpu_bic
from run_temperature_t3 import assemble, wall_geometry, jayatilleke, latest


def resistance_operator(E,W,owner,wa,h,rhocp,n):
    # R_f = area*h/(rho cp) * outer(face test average, tet centroid trial average).
    # q_in = h*(Tw-Tc). The face load is distributed on the three face nodes,
    # exactly as in T3. This is a nonlocal Robin operator, generally nonsymmetric.
    a=wa*h/rhocp
    rows=np.repeat(W,4,axis=1).ravel()
    cols=np.tile(E[owner],(1,3)).ravel()
    R=coo_matrix((np.repeat(a/12,12),(rows,cols)),shape=(n,n)).tocsr()
    bunit=np.bincount(W.ravel(),weights=np.repeat(a/3,3),minlength=n)
    err=np.linalg.norm(R@np.ones(n)-bunit)/np.linalg.norm(bunit)
    if err>1e-12:raise RuntimeError('wall resistance constant-field audit failed')
    return R,bunit,float(err)


def end_flux(X,E,F,theta,aa,rhocp):
    eo,_,ar,normal,_=wall_geometry(X,E,F)
    tet=E[eo];J=(X[tet[:,1:]]-X[tet[:,:1]]).transpose(0,2,1)
    g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J))
    gt=np.einsum('ei,eia->ea',theta[tet],g)
    return float(-rhocp*np.sum(ar*aa[F].mean(1)*np.einsum('ij,ij->i',normal,gt)))


def run(c):
    start=time.perf_counter()
    flow=P(c['flow_run']) if c.get('flow_run') else latest(c['flow_prefix'])
    fc=json.loads((flow/'case.json').read_text());fr=json.loads((flow/'result.json').read_text())
    with np.load(flow/'checkpoint.npz') as f:cp={k:f[k] for k in f.files}
    X,E,u,p,nut=[cp[k] for k in ('X','E','u','p','nut')];nut=nut.reshape(-1)
    with np.load(fc['mesh']) as f:m={k:f[k] for k in f.files}
    if not np.array_equal(X,m['X']) or not np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1)):raise ValueError('flow mesh mismatch')
    if not np.isfinite(np.r_[u.ravel(),p.ravel(),nut]).all() or np.any(nut<0) or np.max(nut)<=0:raise ValueError('invalid SST fields')
    if fr.get('diverged'):raise ValueError('flow run reports divergence')
    if fc.get('wall_sampling','centroid')!='centroid':raise ValueError('T4 requires centroid SST wall state')
    if fr.get('converged') is False:print('NOTE: frozen flow not formally converged; verify its saved physical diagnostics',flush=True)
    I,O,W=[m[k] for k in ('inlet_faces','outlet_faces','wall_faces')]
    axis=m['axis']/np.linalg.norm(m['axis']);D=float(m['diameter']);nu=float(fc['nu']);rho=float(fc.get('density',1));Pr=float(c['Pr']);Prt=float(c['Prt']);rhocp=rho*float(c['cp']);Tin=float(c['inlet_temperature']);Tw=float(c['wall_temperature']);dTw=Tw-Tin;k=rhocp*nu/Pr
    if min(nu,Pr,Prt,rhocp,D)<=0 or not np.isfinite(dTw) or dTw==0:raise ValueError('positive properties and nonzero wall-inlet temperature difference required')
    t=time.perf_counter();A,_,geo,audit=assemble(X,E,u,nut,I,O,W,axis,nu,Pr,Prt,0.,rhocp,float(c['supg']),bool(c.get('bf3_advection',True) and fc.get('bf3',True)))
    owner,opp,wa,wn,y=geo
    st=cp['adaptive_wall_states'];ut=st[:,4].copy()
    if st.shape!=(len(W),8) or np.any(~np.isfinite(ut)) or np.any(ut<=0):raise ValueError('invalid centroid friction velocity')
    yp=y*ut/nu;Tp,cross=jayatilleke(yp,Pr,Prt,float(c['kappa']),float(c['E_log']));h=rhocp*ut/Tp
    if not np.all(np.isfinite(h)&(h>0)):raise ValueError('invalid thermal wall coefficient')
    R,bunit,const_audit=resistance_operator(E,W,owner,wa,h,rhocp,len(X));Mfull=(A+R).tocsr();b=bunit*dTw;assembly=time.perf_counter()-t
    fixed=np.unique(I);free=np.setdiff1d(np.arange(len(X)),fixed);M=Mfull[free][:,free].tocsr();rhs=b[free];theta=np.zeros(len(X));t=time.perf_counter();solver=c['linear_solver']
    if solver=='direct_lu':theta[free]=spsolve(M,rhs);its=1
    elif solver=='gpu_bicgstab':theta[free],its=gpu_bic(M,rhs,float(c['linear_rtol']),int(c['linear_maxiter']))
    else:raise ValueError('unknown solver')
    solve=time.perf_counter()-t;res=Mfull@theta-b;rel=float(np.linalg.norm(res[free])/max(np.linalg.norm(rhs),1e-300))
    if not np.all(np.isfinite(theta)):raise RuntimeError('nonfinite temperature solution')
    Tc=theta[E[owner]].mean(1);q=h*(dTw-Tc)
    # Independent replay: recovered variable q must give exactly the original T3 face load.
    bq=np.bincount(W.ravel(),weights=np.repeat(wa*q/rhocp/3,3),minlength=len(X))
    replay=float(np.linalg.norm((b-R@theta)-bq)/max(np.linalg.norm(bq),1e-300))
    if replay>1e-11:raise RuntimeError('wall flux load parity failed')
    chf_res=A@theta-bq
    replay_res=float(np.linalg.norm(chf_res[free])/max(np.linalg.norm(bq[free]),1e-300))
    s,Q,Tb,Traw,_=sections(m,X,u,theta,axis,D,1.,k);L=s[-1]-s[0];xs=(s[:-1]+s[1:])/2
    xface=(X[W].mean(1)-X[I].mean(axis=(0,1)))@axis+s[0];idx=np.clip(np.searchsorted(s,xface,side='right')-1,0,len(xs)-1);area=np.bincount(idx,weights=wa,minlength=len(xs))
    if np.any(area<=0):raise ValueError('empty wall slab')
    qbar=np.bincount(idx,weights=wa*q,minlength=len(xs))/area
    tcbar=np.bincount(idx,weights=wa*Tc,minlength=len(xs))/area
    bulk=np.interp(xs,s,Tb);delta=dTw-np.bincount(idx,weights=wa*np.interp(xface,s,Tb),minlength=len(xs))/area
    Nu=qbar*D/(k*delta);sel=(xs>=s[0]+.6*L)&(xs<=s[0]+.8*L)
    mean=float(np.average(Nu[sel],weights=area[sel]));Re=float(Q[0]/m['section_area'].sum()*D/nu)
    # Bulk-deficit decay, neglecting axial conductive flux and local Q variation.
    ss=(s>=s[0]+.6*L)&(s<=s[0]+.8*L);deficit=dTw-Tb[ss]
    decay=float('nan') if np.any(deficit/dTw<=0) else float(-np.polyfit(s[ss],np.log(np.abs(deficit)),1)[0]*rhocp*np.mean(Q[ss])*D/(k*(wa.sum()/L)))
    reference=float(c['reference_Nu']) if abs(Re/c['reference_Re']-1)<.01 and abs(Pr/c['reference_Pr']-1)<1e-6 else None
    heat=float(np.dot(wa,q));adv=float(rhocp*(Q[-1]*Tb[-1]-Q[0]*Tb[0]));reaction=float(rhocp*res[fixed].sum());aa=nu/Pr+nut/Prt;ends=[end_flux(X,E,F,theta,aa,rhocp) for F in (I,O)]
    fwall=float(8*np.average(ut**2,weights=wa)/(Q[0]/m['section_area'].sum())**2)
    gn=float((fwall/8)*(Re-1000)*Pr/(1+12.7*np.sqrt(fwall/8)*(Pr**(2/3)-1)))
    den=max(abs(heat),1e-300);hmin,hmax=float(h.min()),float(h.max())
    out=P(c['output']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    d=dict(flow_run=str(flow),flow_it=int(cp['it']),flow_model=fc.get('turbulence_model'),flow_converged=fr.get('converged'),flow_nonlinear_mom=fr.get('final_mom_rtol'),flow_nonlinear_cont=fr.get('final_cont_rtol'),Re=Re,Pr=Pr,Prt=Prt,T_inlet_K=Tin,T_wall_K=Tw,Tb_out_K=float(Tin+Tb[-1]),Nu_DNS_CWT=reference,Nu_mean_30_40D=mean,Nu_error_pct=None if reference is None else 100*(mean/reference-1),Nu_bulk_decay_30_40D=decay,Nu_bulk_decay_error_pct=None if reference is None else 100*(decay/reference-1),Nu_Gnielinski_own_wall_f=gn,f_wall_from_utau=fwall,yplus_min=float(yp.min()),yplus_mean=float(np.average(yp,weights=wa)),yplus_max=float(yp.max()),thermal_crossover_yplus=float(cross),h_wall_min_W_m2K=hmin,h_wall_mean_W_m2K=float(np.average(h,weights=wa)),h_wall_max_W_m2K=hmax,q_wall_min_W_m2=float(q.min()),q_wall_max_W_m2=float(q.max()),reverse_heat_area_pct=float(100*wa[q*dTw<0].sum()/wa.sum()),wall_heat_W=heat,advective_heat_W=adv,inlet_reaction_W=reaction,discrete_energy_imbalance_pct=100*(adv-heat-reaction)/den,direct_inlet_outward_heat_W=ends[0],direct_outlet_outward_heat_W=ends[1],energy_imbalance_direct_end_flux_pct=100*(adv+sum(ends)-heat)/den,Q_in=float(Q[0]),Q_out=float(Q[-1]),section_flux_error_pct=float(100*np.max(abs(Q/Q[0]-1))),developed_Q_over_Qin=float(np.mean(Q[ss])/Q[0]),wall_operator_constant_field_rel=const_audit,wall_operator_flux_replay_rel=replay,variable_flux_free_residual=replay_res,T_min_K=float(Tin+theta.min()),T_max_K=float(Tin+theta.max()),wall_model='implicit_centroid_resistance_face_load',linear_solver=solver,linear_residual=rel,linear_iterations=its,assembly_s=assembly,solve_s=solve,converged=bool(rel<max(1e-8,10*c['linear_rtol'])),**audit)
    np.savetxt(out/'sections.csv',np.c_[(xs-s[0])/D,np.interp(xs,s,Q),Tin+bulk,np.full(len(xs),Tw),Tin+tcbar,qbar,Nu,Tin+np.interp(xs,s,Traw)],delimiter=',',header='x_D,Q,Tb_K,Tw_physical_K,Tc_K,q_W_m2,Nu,Twall_nodal_K',comments='')
    np.savez(out/'temperature.npz',X=X,E=E,u=u,p=p,T=Tin+theta,nut=nut,wall_faces=W,wall_owner=owner,wall_area=wa,wall_q=q,wall_h=h,wall_yplus=yp,utau=ut,Tw_face=np.full(len(W),Tw),Tc_face=Tin+Tc)
    if c.get('write_vtu',True):write_vtu(out/'thermal.vtu',X,E,u,p,Tin+theta)
    d['seconds']=time.perf_counter()-start;(out/'result.json').write_text(json.dumps(d,indent=2));(out/'case.json').write_text(json.dumps(c,indent=2));print('OUTPUT',out);print(json.dumps(d,indent=2));return d

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');args=a.parse_args();d=run(json.loads(P(args.case).read_text()));raise SystemExit(0 if d['converged'] else 3)
