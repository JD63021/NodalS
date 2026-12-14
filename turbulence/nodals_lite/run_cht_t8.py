#!/usr/bin/env python3
"""T8 first experiment: T7 reference assembly with native iterative physical solve.
Separate fluid and solid trace DOFs; face-mean solid temperature and fluid tet centroid.
"""
import argparse,json,time,warnings
from datetime import datetime
from pathlib import Path as P
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve,MatrixRankWarning
from thermal_linear_t8 import solve_compare
from run_cht_t6 import shell
from run_solid_t5 import assemble_conduction,write_vtu
from run_temperature import sections
from run_temperature_t3 import assemble,jayatilleke
from run_temperature_t4 import resistance_operator,end_flux

def lift(A,n):
    a=A.tocoo();return coo_matrix((a.data,(a.row,a.col)),shape=(n,n)).tocsr()

def interface_operator(E,W,Ws,owner,area,h,n):
    # L = (face mean on solid - face mean on fluid tests) ^T H
    #     (face mean on solid - centroid mean on fluid trials).
    # q positive from solid to fluid. The test and trial operators differ.
    nf=len(W);f=E[owner];ix=np.arange(nf)
    def avg(nodes):
        p=nodes.shape[1];return coo_matrix((np.full(nf*p,1./p),(np.repeat(ix,p),nodes.ravel())),shape=(nf,n)).tocsr()
    F,S,C=avg(W),avg(Ws),avg(f)
    B=S-F;D=S-C;K=(B.T@D.multiply((area*h)[:,None])).tocsr()
    return K,F,S,C

def solve(A,b,fixed,values):
    theta=values.copy();free=np.setdiff1d(np.arange(len(b)),fixed);rhs=b[free]-A[free]@theta
    t=time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('error',MatrixRankWarning);theta[free]=spsolve(A[free][:,free].tocsc(),rhs)
    sec=time.perf_counter()-t;r=A@theta-b;rel=float(np.linalg.norm(r[free])/max(np.linalg.norm(rhs),1e-300))
    if not np.isfinite(theta).all():raise RuntimeError('nonfinite temperature')
    return theta,r,free,rel,sec

def run(c):
    t0=time.perf_counter();flow=P(c['flow_run']);fc=json.loads((flow/'case.json').read_text());fr=json.loads((flow/'result.json').read_text());cp=dict(np.load(flow/'checkpoint.npz'));m=dict(np.load(fc['mesh']))
    Xf,Ef,u,nut=[cp[k] for k in ('X','E','u','nut')];nut=nut.ravel();nf=len(Xf);ne=len(Ef)
    if not np.array_equal(Xf,m['X']) or not np.array_equal(np.sort(Ef,axis=1),np.sort(m['E'],axis=1)):raise ValueError('flow mesh mismatch')
    if fc.get('wall_sampling')!='centroid' or fr.get('diverged') or not np.isfinite(np.r_[u.ravel(),nut]).all() or np.any(nut<0) or nut.max()<=0:raise ValueError('select stable centroid SST checkpoint')
    if fr.get('converged') is False:print('NOTE: flow stopping criterion not met; using explicitly selected frozen checkpoint',flush=True)
    I,O,W=[m[k] for k in ('inlet_faces','outlet_faces','wall_faces')];axis=m['axis']/np.linalg.norm(m['axis']);D=float(m['diameter']);L=np.ptp(Xf@axis)
    if not np.allclose(axis,[0,0,1]):raise ValueError('T7 shell generator requires z-axis pipe')
    rho=float(fc.get('density',1));rhocp=rho*float(c['cp']);nu=float(fc['nu']);Pr=float(c['Pr']);Prt=float(c['Prt']);kf=rhocp*nu/Pr;ks=float(c['solid_material']['conductivity_W_mK']);qv=float(c['heat_generation_W_m3']);Tin=float(c['inlet_temperature'])
    if min(rhocp,nu,Pr,Prt,ks,qv,D,float(c['solid_thickness_m']))<=0:raise ValueError('positive properties required')
    t=time.perf_counter();X0,E0,region,F0,eo,opp0,ext,inter=shell(m,float(c['solid_thickness_m']),int(c['solid_radial_cells']));Es0=E0[ne:];interface=np.unique(W);mapping=np.arange(len(X0));mapping[interface]=len(X0)+np.arange(len(interface));X=np.vstack((X0,Xf[interface]));Es=mapping[Es0];Ws=mapping[W];n=len(X);E=np.vstack((Ef,Es));solid=np.unique(Es)
    if np.intersect1d(solid,np.unique(Ef)).size or not np.array_equal(X[W],X[Ws]):raise RuntimeError('interface DOF/coordinate audit failed')
    Af0,_,geo,audit=assemble(Xf,Ef,u,nut,I,O,W,axis,nu,Pr,Prt,0.,rhocp,float(c['supg']),bool(c.get('bf3_advection',True) and fc.get('bf3',True)));Af=lift(Af0*rhocp,n)
    owner,_,wa,wn,y=geo;st=cp['adaptive_wall_states'];ut=st[:,4]
    if st.shape!=(len(W),8) or not np.all(np.isfinite(ut)&(ut>0)):raise ValueError('invalid wall state')
    yp=y*ut/nu;Tp,cross=jayatilleke(yp,Pr,Prt,float(c['kappa']),float(c['E_log']));h=rhocp*ut/Tp
    As,b,_,_,gs,Vs=assemble_conduction(X,Es,np.zeros(len(Es),int),[ks],[qv]);heat=float(b.sum());K,F,S,C=interface_operator(Ef,W,Ws,owner,wa,h,n);A=(Af+As+K).tocsr();assembly=time.perf_counter()-t
    constant=float(np.linalg.norm(K@np.ones(n))/max(np.linalg.norm(wa*h),1e-300));conservation=float(np.linalg.norm(np.asarray(K.sum(0)).ravel())/max(np.linalg.norm(wa*h),1e-300))
    fixedf=np.unique(I);zero=np.zeros(n)
    # T7A: prescribe all solid DOFs; recover independent T4 matrix solution exactly.
    tw=float(c['limit_wall_temperature'])-Tin;bc=zero.copy();bc[solid]=tw;fixed=np.r_[fixedf,solid];tl,rl,fl,limres,limsec=solve(A,np.zeros(n),fixed,bc)
    R,bunit,_=resistance_operator(Ef,W,owner,wa,h,rhocp,nf);t4,_,_,t4res,t4sec=solve(Af0+R,bunit*tw,fixedf,np.zeros(nf));ql=h*(tw-t4[Ef[owner]].mean(1));q7=h*(S@tl-C@tl)
    limerr=float(np.linalg.norm(tl[:nf]-t4)/max(np.linalg.norm(t4),1e-300));limflux=float(np.linalg.norm(q7-ql)/max(np.linalg.norm(ql),1e-300))
    # T7B: only inlet fixed; solid exterior and both solid ends insulated.
    theta,res,free,rel,sec,linear_stats=solve_compare(A,b,fixedf,zero,c);Ts=S@theta;Tc=C@theta;q=h*(Ts-Tc);load=wa*q;transfer=float(load.sum());rf=Af@theta;rs=As@theta-b;ff=F.T@load;ss=S.T@load
    replay=float(np.linalg.norm(K@theta-(ss-ff))/max(np.linalg.norm(ss-ff),1e-300));fluid_replay=float(np.linalg.norm((rf-ff)[np.setdiff1d(np.arange(nf),fixedf)])/max(np.linalg.norm(ff),1e-300));solid_replay=float(np.linalg.norm((rs+ss)[solid])/max(np.linalg.norm(ss),1e-300));inlet=float(res[fixedf].sum())
    s,Q,Tb,Traw,_=sections(m,Xf,u,theta[:nf],axis,D,1.,kf);xs=(s[1:]+s[:-1])/2;xf=(X[W].mean(1)-X[I].mean(axis=(0,1)))@axis+s[0];idx=np.clip(np.searchsorted(s,xf,side='right')-1,0,len(xs)-1);area=np.bincount(idx,weights=wa,minlength=len(xs));
    if np.any(area<=0):raise ValueError('empty wall slab')
    def avg(v):return np.bincount(idx,weights=wa*v,minlength=len(xs))/area
    delta=avg(Ts-np.interp(xf,s,Tb));qbar=avg(q);Nu=np.divide(qbar*D,kf*delta,out=np.full_like(delta,np.nan),where=np.abs(delta)>1e-14);sel=(xs>=s[0]+.6*L)&(xs<=s[0]+.8*L);mean=float(np.average(Nu[sel],weights=area[sel]));Re=float(Q[0]/m['section_area'].sum()*D/nu)
    _,_,Tb4,_,_=sections(m,Xf,u,t4,axis,D,1.,kf);delta4=tw-avg(np.interp(xf,s,Tb4));nu4=avg(ql)*D/(kf*delta4);limit_nu=float(np.average(nu4[sel],weights=area[sel]));adv=float(rhocp*(Q[-1]*Tb[-1]-Q[0]*Tb[0]));den=max(abs(heat),1e-300);direct_ends=[end_flux(Xf,Ef,faces,theta[:nf],nu/Pr+nut/Prt,rhocp) for faces in (I,O)]
    # Independent solid P1 gradient at interface: outward from solid towards fluid.
    si=np.where(region[eo[inter]]==1,inter,inter+1);face=X0[F0[si]];av=np.cross(face[:,1]-face[:,0],face[:,2]-face[:,0])/2;av*=np.where(np.einsum('ij,ij->i',av,X0[opp0[si]]-face[:,0])>0,-1.,1.)[:,None];grad=np.einsum('ei,eia->ea',theta[Es],gs);raw_s=float(-ks*np.sum(np.einsum('ij,ij->i',grad[eo[si]-ne],av)))
    reference=float(c['reference_Nu']) if abs(Re/float(c['reference_Re'])-1)<.01 and abs(Pr/float(c['reference_Pr'])-1)<1e-6 else None
    out=P(c['output']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);(out/'case.json').write_text(json.dumps(c,indent=2))
    d=dict(flow_run=str(flow),flow_it=int(cp['it']),flow_model=fc.get('turbulence_model'),flow_converged=fr.get('converged'),flow_nonlinear_mom=fr.get('final_mom_rtol'),flow_nonlinear_cont=fr.get('final_cont_rtol'),Re=Re,Pr=Pr,Prt=Prt,fluid_tets=ne,solid_tets=len(Es),temperature_dofs=n,interface_faces=len(W),interface_duplicate_nodes=len(interface),conductivity_fluid=kf,conductivity_solid=ks,heat_generated_W=heat,interface_heat_W=transfer,solid_reaction_outward_W=float(-rs[solid].sum()),fluid_reaction_inward_excluding_inlet_W=float(rf[np.setdiff1d(interface,fixedf)].sum()),interface_load_at_fixed_inlet_W=float(ff[fixedf].sum()),outlet_advective_gain_W=adv,inlet_reaction_W=inlet,global_energy_error_pct=100*(adv-heat-inlet)/den,solid_energy_error_pct=100*(transfer-heat)/den,fluid_energy_error_pct=100*(adv-transfer-inlet)/den,fluid_direct_end_energy_error_pct=100*(adv+sum(direct_ends)-transfer)/den,solid_direct_interface_heat_W=raw_s,solid_direct_interface_error_pct=100*(raw_s-transfer)/den,interface_constant_field_rel=constant,interface_column_balance_rel=conservation,interface_flux_replay_rel=replay,fluid_residual_replay_rel=fluid_replay,solid_residual_replay_rel=solid_replay,limit_T4_Nu_mean_30_40D=limit_nu,limit_T4_temperature_rel=limerr,limit_T4_flux_rel=limflux,limit_linear_residual=limres,limit_T4_linear_residual=t4res,limit_solve_s=limsec,limit_T4_solve_s=t4sec,Nu_mean_30_40D=mean,Nu_DNS_CHF_comparison=reference,Nu_error_pct=None if reference is None else 100*(mean/reference-1),Nu_reference_note='CHF DNS is comparison only; conjugate interface flux varies axially',yplus_mean=float(np.average(yp,weights=wa)),h_mean_W_m2K=float(np.average(h,weights=wa)),q_min_W_m2=float(q.min()),q_max_W_m2=float(q.max()),reverse_heat_area_pct=float(100*wa[q<0].sum()/wa.sum()),Tb_out_K=float(Tin+Tb[-1]),solid_Tmax_K=float(Tin+theta[solid].max()),fluid_Tmax_K=float(Tin+theta[:nf].max()),fluid_Tmin_K=float(Tin+theta[:nf].min()),interface_solid_minus_centroid_mean_K=float(np.average(Ts-Tc,weights=wa)),section_flux_error_pct=float(100*np.max(abs(Q/Q[0]-1))),linear_residual=rel,assembly_s=assembly,solve_s=sec,**audit)
    d['pass']=bool(max(constant,conservation,replay,limerr,limflux)<1e-9 and max(rel,limres,t4res,fluid_replay,solid_replay)<1e-7 and max(abs(d[k]) for k in ('global_energy_error_pct','solid_energy_error_pct','fluid_energy_error_pct'))<1e-5 and np.all(np.isfinite(Nu[sel])) and mean>0)
    d['t8_linear']=linear_stats
    d['pass']=bool(linear_stats['iterative_pass'] and max(constant,conservation,replay,limerr,limflux)<1e-9 and max(abs(d[k]) for k in ('global_energy_error_pct','solid_energy_error_pct','fluid_energy_error_pct'))<float(c['energy_accept_pct']) and np.all(np.isfinite(Nu[sel])) and mean>0)
    d['Nu_within_comparison_target']=None if reference is None else bool(abs(d['Nu_error_pct'])<float(c['Nu_accept_pct']))
    np.savetxt(out/'sections.csv',np.c_[(xs-s[0])/D,np.interp(xs,s,Q),Tin+np.interp(xs,s,Tb),Tin+avg(Ts),Tin+avg(Tc),qbar,Nu,Tin+np.interp(xs,s,Traw)],delimiter=',',header='x_D,Q,Tb_K,Ts_wall_K,Tc_K,q_W_m2,Nu,Twall_fluid_nodal_K',comments='')
    np.savez_compressed(out/'checkpoint.npz',X=X,E=E,T=Tin+theta,material_id=region,fluid_u=u,fluid_interface_faces=W,solid_interface_faces=Ws,wall_h=h,wall_q=q,wall_yplus=yp,solid_face_T=Tin+Ts,fluid_centroid_T=Tin+Tc)
    if c.get('save_vtu',True):write_vtu(out/'temperature.vtu',X,E,Tin+theta,region,np.array([kf,ks]),np.array([0.,qv]))
    d['seconds']=time.perf_counter()-t0;(out/'result.json').write_text(json.dumps(d,indent=2));print('OUTPUT',out);print(json.dumps(d,indent=2));print('T8','PASS' if d['pass'] else 'FAIL');return d
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();raise SystemExit(0 if run(json.loads(P(a.case).read_text()))['pass'] else 2)
