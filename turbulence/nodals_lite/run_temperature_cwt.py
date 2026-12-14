#!/usr/bin/env python3
"""T2: constant-temperature wall, frozen laminar flow; uses T1 assembly."""
import argparse,json,time
from datetime import datetime
from pathlib import Path as P
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from run_temperature import assemble,facegeom,latest,gpu_bic,sections,write_vtu

NU=3.6567934578

def inlet_matrix(X,u,I,axis,n):
    # Conservative boundary term on inlet, including prescribed hot rim.
    N=np.vstack(([1/3]*3,*[np.roll([.6,.2,.2],j) for j in range(3)]))
    w=np.array([-27,25,25,25])/48; a,_=facegeom(X,I)
    un=-(u[I]@axis)@N.T
    K=a[:,None,None]*np.einsum('q,fq,qi,qj->fij',w,un,N,N)
    return coo_matrix((K.ravel(),(np.repeat(I,3,axis=1).ravel(),np.tile(I,(1,3)).ravel())),shape=(n,n)).tocsr()

def direct_flux(X,E,gradT,F,k):
    # Find the unique tetrahedron adjacent to each exterior face; orient outward.
    lookup={tuple(sorted(f)):i for i,f in enumerate(F)}; owner=np.full(len(F),-1,int); opp=owner.copy()
    for j in range(4):
        local=[i for i in range(4) if i!=j]
        for e,f in enumerate(E[:,local]):
            i=lookup.get(tuple(sorted(f)))
            if i is not None:
                if owner[i]!=-1:raise ValueError('non-boundary face or duplicate adjacency')
                owner[i]=e;opp[i]=E[e,j]
    if np.any(owner<0):raise ValueError('unmatched boundary face')
    a,n=facegeom(X,F);sg=np.sign(np.einsum('ij,ij->i',n,X[F].mean(1)-X[opp]));n*=sg[:,None]
    # Positive means heat entering the fluid.
    return a,k*np.einsum('ij,ij->i',gradT[owner],n)

def exact_deficit(rhat):
    # First Graetz eigenfunction, normalized by velocity-weighted bulk deficit.
    a=[1.]; prev=0.
    for j in range(1,45):
        a.append(-NU/2*(a[-1]-prev)/j**2);prev=a[-2]
    a=np.array(a);j=np.arange(len(a)); bulk=2*np.sum(a/((j+1)*(j+2)))
    return np.polynomial.polynomial.polyval(rhat**2,a)/bulk

def run(cfg):
    start=time.perf_counter();flow=P(cfg['flow_run']) if cfg.get('flow_run') else latest(cfg['flow_prefix']);fr=json.loads((flow/'result.json').read_text());fc=json.loads((flow/'case.json').read_text())
    if not fr.get('converged') or fr.get('diverged'):raise ValueError('Select a converged laminar flow checkpoint')
    with np.load(flow/'checkpoint.npz') as d:X,E,u,p,nut=[d[x] for x in ('X','E','u','p','nut')]
    if np.max(abs(nut))>1e-15:raise ValueError('Laminar only')
    with np.load(fc['mesh']) as f:m={k:f[k] for k in f.files}
    if not np.array_equal(X,m['X']) or not np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1)):raise ValueError('flow mesh mismatch')
    I,O,W=[m[x] for x in ('inlet_faces','outlet_faces','wall_faces')];axis=m['axis']/np.linalg.norm(m['axis']);D=float(m['diameter']);rho=float(fc.get('density',1));cp=float(cfg['cp']);Pr=float(cfg['Pr']);alpha=float(fc['nu'])/Pr;k=rho*cp*alpha;Tin=float(cfg['inlet_temperature']);Twall=float(cfg['wall_temperature']);form=cfg.get('transport_form','conservative');supg=float(cfg.get('supg',1));n=len(X)
    if min(cp,Pr,rho,alpha)<=0 or Twall<=Tin:raise ValueError('positive properties and heated wall required')
    t=time.perf_counter();A,b,grad,V,div=assemble(X,E,u,I,O,W,axis,alpha,0.,rho*cp,supg,form)
    if form=='conservative':A=(A+inlet_matrix(X,u,I,axis,n)).tocsr()
    wn=np.unique(W);inn=np.unique(I);fixed=np.union1d(inn,wn);inonly=np.setdiff1d(inn,wn);free=np.setdiff1d(np.arange(n),fixed);theta=np.zeros(n);theta[wn]=Twall-Tin # wall precedence at rim
    M=A[free][:,free].tocsr();rhs=(b-A@theta)[free];assembly_s=time.perf_counter()-t;t=time.perf_counter();solver=cfg.get('linear_solver','direct_lu')
    if solver=='direct_lu':theta[free]=spsolve(M,rhs);its=1
    elif solver=='gpu_bicgstab':theta[free],its=gpu_bic(M,rhs,float(cfg.get('linear_rtol',1e-10)),int(cfg.get('linear_maxiter',2000)))
    else:raise ValueError('unknown thermal solver')
    solve_s=time.perf_counter()-t;res=A@theta-b;rel=float(np.linalg.norm(res[free])/max(np.linalg.norm(rhs),1e-300));s,Q,Tb,Tw,_=sections(m,X,u,theta,axis,D,0.,k);s=s-s[0];L=float(s[-1]);delta=Tw-Tb;sel=(s>=.6*L)&(s<=.8*L)
    if np.any(delta[sel]<=0):raise ValueError('nonpositive temperature deficit in comparison region')
    # Consistent FE boundary reaction per axial section, integrated over its dual wall area.
    wa,_=facegeom(X,W);lump=np.bincount(W.ravel(),weights=np.repeat(wa/3,3),minlength=n);ids=m['section_nodes'];qreact=rho*cp*np.sum(np.where(lump[ids]>0,res[ids],0),axis=1)/np.sum(lump[ids],axis=1)
    # Direct P1 gradients: area-weighted per axial slab, evaluated at slab midpoint.
    gradT=np.einsum('ei,eia->ea',theta[E],grad);wa,qface=direct_flux(X,E,gradT,W,k);ia,qi=direct_flux(X,E,gradT,I,k);oa,qo=direct_flux(X,E,gradT,O,k)
    x0=float(np.average(X[I].mean(1)@axis,weights=ia));z=X[W].mean(1)@axis-x0;slab=np.clip(np.searchsorted(s,z,side='right')-1,0,len(s)-2);ar=np.bincount(slab,weights=wa,minlength=len(s)-1);qd=np.bincount(slab,weights=wa*qface,minlength=len(s)-1)/ar;mid=(s[:-1]+s[1:])/2;dm=np.interp(mid,s,delta);nud=qd*D/(k*dm);sd=(mid>=.6*L)&(mid<=.8*L)
    nur=qreact*D/(k*delta);slope=float(np.polyfit(s[sel],np.log(delta[sel]),1)[0]);perimeter=wa.sum()/L;nu_bulk=-rho*cp*np.mean(Q[sel])*D*slope/(k*perimeter)
    j=int(np.argmin(abs(s-.7*L)));nodes=ids[j];center=np.average(X[I].mean(1),axis=0,weights=ia);xx=X[nodes]-center;r=np.linalg.norm(xx-np.outer(xx@axis,axis),axis=1);prof=(Tw[j]-theta[nodes])/delta[j];ref=exact_deficit(2*r/D);err=float(100*np.sqrt(np.mean((prof-ref)**2)))
    adv=float(rho*cp*(Q[-1]*Tb[-1]-Q[0]*Tb[0]));wall=float(rho*cp*res[wn].sum());inlet=float(rho*cp*res[inonly].sum());directwall=float(wa@qface);directin=float(ia@qi);directout=float(oa@qo);defect=float(rho*cp*np.sum(V*div*theta[E].mean(1)));scale=max(abs(wall),1e-30)
    result=dict(flow_run=str(flow),solver=solver,transport_form=form,Re=fr['Re'],Pr=Pr,alpha=alpha,conductivity=k,T_wall_K=Twall,T_inlet_prescribed_K=Tin,Tb_in_K=float(Tin+Tb[0]),Tb_out_K=float(Tin+Tb[-1]),Nu_exact=NU,Nu_mean_30_40D=float(np.mean(nur[sel])),Nu_error_pct=float(100*(np.mean(nur[sel])/NU-1)),Nu_direct_mean_30_40D=float(np.mean(nud[sd])),Nu_direct_error_pct=float(100*(np.mean(nud[sd])/NU-1)),Nu_bulk_decay_30_40D=float(nu_bulk),Nu_bulk_decay_error_pct=float(100*(nu_bulk/NU-1)),Nu_at_35D=float(nur[j]),normalized_radial_deficit_RMS_pct=err,wall_reaction_heat_W=wall,inlet_only_reaction_heat_W=inlet,advective_heat_W=adv,discrete_energy_imbalance_pct=float(100*(adv-wall-inlet-(defect if form=='advective' else 0))/scale),advective_form_mass_defect_W=defect,direct_wall_heat_W=directwall,direct_inlet_heat_W=directin,direct_outlet_heat_W=directout,direct_energy_imbalance_pct=float(100*(adv-directwall-directin-directout)/scale),developed_Q_over_Qin=float(np.mean(Q[sel])/Q[0]),T_min_K=float(Tin+theta.min()),T_max_K=float(Tin+theta.max()),wall_temperature_error_K=float(np.max(abs(theta[wn]-(Twall-Tin)))),linear_residual=rel,linear_iterations=its,assembly_s=assembly_s,solve_s=solve_s,seconds=time.perf_counter()-start,converged=bool(np.isfinite(theta).all() and rel<=max(1e-8,10*cfg.get('linear_rtol',1e-10))))
    out=P(cfg['output']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);(out/'result.json').write_text(json.dumps(result,indent=2));(out/'case.json').write_text(json.dumps(cfg,indent=2));np.savez(out/'temperature.npz',X=X,E=E,u=u,p=p,T=Tin+theta,r=r,deficit_normalized=prof,profile_exact=ref);np.savetxt(out/'sections.csv',np.c_[s/D,Q,Tin+Tb,Tin+Tw,nur,qreact],delimiter=',',header='x_D,Q,Tb_K,Tw_K,Nu_reaction,q_reaction_W_m2',comments='');np.savetxt(out/'direct_wall.csv',np.c_[mid/D,nud,qd],delimiter=',',header='x_D,Nu_direct,q_direct_W_m2',comments='');write_vtu(out/'thermal.vtu',X,E,u,p,Tin+theta);print('OUTPUT',out);print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');c=a.parse_args();r=run(json.loads(P(c.case).read_text()));raise SystemExit(0 if r['converged'] else 3)
