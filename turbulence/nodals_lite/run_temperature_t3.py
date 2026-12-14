#!/usr/bin/env python3
"""Frozen SST P1 thermal CHF with BF3 volume advection and centroid wall reconstruction."""
import argparse,json,time
from pathlib import Path as P
from datetime import datetime
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from run_temperature import facegeom, sections, write_vtu, gpu_bic, NQ, MFACE
LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
def wall_geometry(X,E,W):
    # Map by sorted vertex triple; preserve the mesh wall-face order of saved SST states.
    target={tuple(sorted(f)):i for i,f in enumerate(W)}
    if len(target)!=len(W):raise ValueError('duplicate wall faces')
    owner=np.full(len(W),-1);opp=np.full(len(W),-1);wallnodes=np.unique(W)
    for j,loc in enumerate(LOCAL):
        f=E[:,loc];cand=np.flatnonzero(np.isin(f,wallnodes).all(1))
        for e in cand:
            i=target.get(tuple(sorted(f[e])))
            if i is not None:
                if owner[i]>=0:raise ValueError('wall face has multiple owners')
                owner[i]=e;opp[i]=j
    if np.any(owner<0):raise ValueError('missing wall owner')
    area,n=facegeom(X,W);delta=X[W].mean(1)-X[E[owner]].mean(1);n*=np.sign(np.einsum('ij,ij->i',n,delta))[:,None];y=np.einsum('ij,ij->i',n,delta)
    if np.any(y<=0):raise ValueError('nonpositive centroid wall distance')
    return owner,opp,area,n,y

def symmetric_degree6():
    # Same normalized symmetric rule as NodalS-lite tet_element.hpp.
    N=[];w=[]
    for a,b,weight in ((.3561913862225449,.2146028712591517,.0399227502581679),(.877978124396166,.0406739585346113,.0100772110553207),(.0329863295731731,.3223378901422757,.0553571815436544)):
        for i in range(4):
            row=np.full(4,b);row[i]=a;N.append(row);w.append(weight)
    for i in range(4):
        for j in range(4):
            if i==j:continue
            row=np.full(4,.0636610018750175);row[i]=.2696723314583159;row[j]=.6030056647916491;N.append(row);w.append(.0482142857142857)
    N=np.asarray(N);w=np.asarray(w);assert np.allclose(N.sum(1),1) and abs(w.sum()-1)<1e-13;return N,w

def assemble(X,E,u,nut,I,O,W,axis,nu,Pr,Prt,q,rhocp,supg,bf):
    n=len(X);ne=len(E);owner,opp,wa,wn,y=wall_geometry(X,E,W)
    coeff=np.zeros((ne,4,3));vn=np.einsum('fja,fa->fj',u[W],wn);amp=-20/27*vn.sum(1) if bf else np.zeros(len(W));coeff[owner,opp]=amp[:,None]*wn
    aa=nu/Pr+nut/Prt;vals=np.empty((ne,4,4));wall=np.any(coeff!=0,axis=(1,2));div2=0.;volsum=0.
    for ids,N,wt in ((np.flatnonzero(~wall),NQ,np.full(4,.25)),(np.flatnonzero(wall),*symmetric_degree6())):
        for lo in range(0,len(ids),2048):
            ix=ids[lo:lo+2048];e=E[ix];J=(X[e[:,1:]]-X[e[:,:1]]).transpose(0,2,1);V=abs(np.linalg.det(J))/6;g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J));ue=u[e];wind=np.einsum('qi,eia->eqa',N,ue);div=np.broadcast_to(np.einsum('eia,eia->e',ue,g)[:,None],wind.shape[:2]).copy()
            if np.any(coeff[ix]):
                for j,loc in enumerate(LOCAL):
                    cf=coeff[ix,j];bubble=27*np.prod(N[:,loc],axis=1);wind+=bubble[None,:,None]*cf[:,None,:]
                    for l in loc:
                        oth=loc[loc!=l];dB=27*np.prod(N[:,oth],axis=1);div+=np.einsum('ea,ea->e',cf,g[:,l])[:,None]*dB
            adv=np.einsum('eqa,eia->eqi',wind,g);a=aa[e]@N.T;ga=np.einsum('ei,eia->ea',aa[e],g);G=(4**(1/3))/2*np.einsum('eia,eib->eab',g,g)
            tau=1/np.sqrt(np.einsum('eqa,eab,eqb->eq',wind,G,wind)+36*a*a*np.sum(G*G,axis=(1,2))[:,None]);strong=adv+div[:,:,None]*N[None,:,:]-np.einsum('ea,eia->ei',ga,g)[:,None,:]
            K=V[:,None,None]*(np.einsum('eq,q->e',a,wt)[:,None,None]*np.einsum('eia,eja->eij',g,g)-np.einsum('q,eqi,qj->eij',wt,adv,N)+supg*np.einsum('q,eq,eqi,eqj->eij',wt,tau,adv,strong));vals[ix]=K;div2+=float(np.sum(V*np.einsum('eq,q->e',div**2,wt)));volsum+=V.sum()
    N=np.vstack(([1/3]*3,np.roll([.6,.2,.2],0),np.roll([.6,.2,.2],1),np.roll([.6,.2,.2],2)));w=np.array([-27,25,25,25])/48;area,_=facegeom(X,O);un=(u[O]@axis)@N.T;Ko=area[:,None,None]*np.einsum('q,fq,qi,qj->fij',w,un,N,N)
    A=coo_matrix((np.r_[vals.ravel(),Ko.ravel()],(np.r_[np.repeat(E,4,axis=1).ravel(),np.repeat(O,3,axis=1).ravel()],np.r_[np.tile(E,(1,4)).ravel(),np.tile(O,(1,3)).ravel()])),shape=(n,n)).tocsr();A.sort_indices();b=np.bincount(W.ravel(),weights=np.repeat(wa*q/rhocp/3,3),minlength=n)
    return A,b,(owner,opp,wa,wn,y),dict(bf3_faces=int(np.count_nonzero(amp)),max_integrated_wall_normal=float(np.max(abs(vn.mean(1)+.45*amp))),div_rms=float(np.sqrt(div2/volsum)))

def jayatilleke(yp,Pr,Prt,kappa,Elog):
    # Match linear and outer log branches at the larger positive intersection.
    from scipy.optimize import brentq
    rat=Pr/Prt;Pj=9.24*(rat**.75-1)*(1+.28*np.exp(-.007*rat));f=lambda z:Pr*z-Prt*(np.log(Elog*z)/kappa+Pj)
    lo=Prt/(kappa*Pr);hi=max(30.,2*lo)
    if f(lo)>=0:raise ValueError('no Jayatilleke crossover for requested Pr/Prt')
    while f(hi)<0:hi*=2
    cross=brentq(f,lo,hi);out=Pr*yp;mask=yp>cross;out[mask]=Prt*(np.log(Elog*yp[mask])/kappa+Pj);return out,cross

def latest(prefix):
    p=P(prefix);runs=sorted(x for x in p.parent.glob(p.name+'_*') if (x/'result.json').exists() and (x/'checkpoint.npz').exists())
    if not runs:raise FileNotFoundError('No completed SST flow run for '+prefix)
    return runs[-1]

def run(c):
    if c.get('thermal_wall_model','jayatilleke_centroid')!='jayatilleke_centroid':raise ValueError('T3 currently supports jayatilleke_centroid only')
    t0=time.perf_counter();flow=P(c['flow_run']) if c.get('flow_run') else latest(c['flow_prefix']);fc=json.loads((flow/'case.json').read_text());fr=json.loads((flow/'result.json').read_text())
    with np.load(flow/'checkpoint.npz') as f:cp={k:f[k] for k in f.files}
    X,E,u,p,nut=[cp[k] for k in ('X','E','u','p','nut')];nut=nut.reshape(-1)
    mesh=P(fc['mesh']);
    with np.load(mesh) as f:m={k:f[k] for k in f.files}
    if not np.array_equal(X,m['X']) or not np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1)):raise ValueError('flow mesh mismatch')
    if not np.isfinite(np.r_[u.ravel(),p,nut]).all() or np.any(nut<0) or np.max(nut)<=0:raise ValueError('invalid SST fields')
    if fr.get('diverged'):raise ValueError('flow run reports divergence')
    if fc.get('wall_sampling','centroid')!='centroid':raise ValueError('T3 uses centroid momentum wall states; select centroid flow')
    I,O,W=[m[k] for k in ('inlet_faces','outlet_faces','wall_faces')];axis=m['axis']/np.linalg.norm(m['axis']);D=float(m['diameter']);nu=float(fc['nu']);rho=float(fc.get('density',1));Pr=float(c['Pr']);Prt=float(c['Prt']);rhocp=rho*float(c['cp']);q=float(c['wall_heat_flux']);Tin=float(c['inlet_temperature']);k=rhocp*nu/Pr
    if min(nu,Pr,Prt,rhocp,q)<=0:raise ValueError('positive properties and heat flux required')
    t=time.perf_counter();A,b,geo,audit=assemble(X,E,u,nut,I,O,W,axis,nu,Pr,Prt,q,rhocp,float(c['supg']),bool(c.get('bf3_advection',True) and fc.get('bf3',True)));assembly=time.perf_counter()-t
    fixed=np.unique(I);free=np.setdiff1d(np.arange(len(X)),fixed);M=A[free][:,free].tocsr();rhs=b[free];theta=np.zeros(len(X));t=time.perf_counter();solver=c['linear_solver']
    if solver=='direct_lu':theta[free]=spsolve(M,rhs);its=1
    elif solver=='gpu_bicgstab':theta[free],its=gpu_bic(M,rhs,c['linear_rtol'],c['linear_maxiter'])
    else:raise ValueError('unknown solver')
    solve=time.perf_counter()-t;res=A@theta-b;rel=float(np.linalg.norm(res[free])/np.linalg.norm(rhs));owner,opp,wa,wn,y=geo
    # Centroid wall state column 4 is u_tau in the integrated SST checkpoint, saved in mesh face order.
    if 'adaptive_wall_states' not in cp:raise ValueError('need integrated SST checkpoint containing adaptive_wall_states (also saved in centroid mode)')
    st=cp['adaptive_wall_states'];ut=st[:,4].copy()
    if st.shape!=(len(W),8) or np.any(~np.isfinite(ut)) or np.any(ut<=0):raise ValueError('invalid centroid friction velocity')
    yp=y*ut/nu;Tp,cross=jayatilleke(yp,Pr,Prt,float(c['kappa']),float(c['E_log']));Ts=theta[E[owner]].mean(1);Twface=Ts+q*Tp/(rhocp*ut)
    s,Q,Tb,Traw,_=sections(m,X,u,theta,axis,D,q,k);L=s[-1]-s[0];xface=(X[W].mean(1)-X[I].mean(axis=(0,1)))@axis+s[0];xs=(s[:-1]+s[1:])/2;idx=np.clip(np.searchsorted(s,xface,side='right')-1,0,len(xs)-1);area=np.bincount(idx,weights=wa,minlength=len(xs));
    if np.any(area<=0):raise ValueError('empty wall slab')
    # Remove bulk axial trend at each face before averaging wall-to-bulk difference.
    tbface=np.interp(xface,s,Tb);dt=np.bincount(idx,weights=wa*(Twface-tbface),minlength=len(xs))/area;Tw=np.interp(xs,s,Tb)+dt;raw=np.interp(xs,s,Traw)-np.interp(xs,s,Tb);Nu=q*D/(k*dt);Nu_raw=q*D/(k*raw);sel=(xs>=s[0]+.6*L)&(xs<=s[0]+.8*L);mean=float(np.average(Nu[sel],weights=area[sel]));Re=float(Q[0]/m['section_area'].sum()*D/nu);heat=q*wa.sum();adv=rhocp*(Q[-1]*Tb[-1]-Q[0]*Tb[0]);reaction=rhocp*res[fixed].sum();f_d=fr.get('f_pressure',fr.get('f_wall'));f_s=8*np.average(ut**2,weights=wa)/(Q[0]/m['section_area'].sum())**2;gn=(f_s/8)*(Re-1000)*Pr/(1+12.7*np.sqrt(f_s/8)*(Pr**(2/3)-1));reference=float(c['reference_Nu']) if abs(Re/c['reference_Re']-1)<.01 and abs(Pr/c['reference_Pr']-1)<1e-6 else None
    # Direct P1 diffusive flux at inlet/outlet: independent of the weak reaction.
    # Conductivity is the effective molecular + eddy value at each face.
    end_heat=[];aa=nu/Pr+nut/Prt
    for F,sign in ((I,-1),(O,1)):
        eo,_,ar,normal,_=wall_geometry(X,E,F);tet=E[eo];J=(X[tet[:,1:]]-X[tet[:,:1]]).transpose(0,2,1);g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J));gt=np.einsum('ei,eia->ea',theta[tet],g);end_heat.append(float(-rhocp*np.sum(ar*aa[F].mean(1)*np.einsum('ij,ij->i',normal,gt))))
    # Raw wall-node temperatures are numerical DOFs, not the physical wall temperature.
    if np.any(dt[sel]<=0):print('WARNING: nonpositive developed wall-to-bulk temperature difference',flush=True)
    out=P(c['output']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);j=int(np.argmin(abs(s-(s[0]+.7*L))));ids=m['section_nodes'][j];center=np.average(X[I].mean(1),axis=0,weights=facegeom(X,I)[0]);dx=X[ids]-center;r=np.linalg.norm(dx-np.outer(dx@axis,axis),axis=1);near=np.argmin(abs(xs-s[j]));utmean=float(np.average(ut,weights=wa));
    d=dict(flow_run=str(flow),flow_it=int(cp['it']),flow_converged=fr.get('converged'),flow_nonlinear_mom=fr.get('final_mom_rtol'),flow_nonlinear_cont=fr.get('final_cont_rtol'),Re=Re,Pr=Pr,Prt=Prt,Nu_DNS=reference,Nu_mean_30_40D=mean,Nu_error_pct=None if reference is None else 100*(mean/reference-1),Nu_raw_wall_mean_30_40D=float(np.average(Nu_raw[sel],weights=area[sel])),Nu_Gnielinski_own_wall_f=float(gn),f_wall_from_utau=float(f_s),f_flow_reported=f_d,Re_tau=float(utmean*D/(2*nu)),yplus_min=float(yp.min()),yplus_mean=float(np.average(yp,weights=wa)),yplus_max=float(yp.max()),wall_area_yplus_30_300_pct=float(100*np.sum(wa[(yp>=30)&(yp<=300)])/wa.sum()),thermal_crossover_yplus=float(cross),Q_in=float(Q[0]),Q_out=float(Q[-1]),section_flux_error_pct=float(100*np.max(abs(Q/Q[0]-1))),Tb_out_K=float(Tin+Tb[-1]),bulk_slope_K_m=float(np.polyfit(s[(s>=.6*L+s[0])&(s<=.8*L+s[0])],Tb[(s>=.6*L+s[0])&(s<=.8*L+s[0])],1)[0]),wall_heat_W=float(heat),advective_heat_W=float(adv),inlet_reaction_W=float(reaction),discrete_energy_imbalance_pct=float(100*(adv-heat-reaction)/heat),direct_inlet_outward_heat_W=end_heat[0],direct_outlet_outward_heat_W=end_heat[1],direct_energy_imbalance_pct=float(100*(adv+sum(end_heat)-heat)/heat),developed_Q_over_Qin=float(np.average(np.interp(xs[sel],s,Q),weights=area[sel])/Q[0]),wall_model='prescribed_flux_plus_centroid_temperature_reconstruction',linear_residual=rel,linear_iterations=its,assembly_s=assembly,solve_s=solve,T_min_K=float(Tin+theta.min()),T_max_K=float(Tin+theta.max()),converged=bool(np.isfinite(theta).all() and rel<max(1e-8,10*c['linear_rtol'])),**audit)
    np.savetxt(out/'sections.csv',np.c_[(xs-s[0])/D,np.interp(xs,s,Q),Tin+np.interp(xs,s,Tb),Tin+Tw,Nu,Nu_raw],delimiter=',',header='x_D,Q,Tb_K,Tw_model_K,Nu_model,Nu_raw',comments='');np.savez(out/'temperature.npz',X=X,E=E,u=u,p=p,T=Tin+theta,nut=nut,r=r,yplus_profile=(D/2-r)*utmean/nu,Tplus_profile=(np.interp(s[j],xs,Tw)-theta[ids])*rhocp*utmean/q,wall_faces=W,Tw_face=Tin+Twface,wall_yplus=yp,utau=ut);d['seconds']=time.perf_counter()-t0;(out/'result.json').write_text(json.dumps(d,indent=2));(out/'case.json').write_text(json.dumps(c,indent=2));
    if c.get('write_vtu',True):write_vtu(out/'thermal.vtu',X,E,u,p,Tin+theta)
    print('OUTPUT',out);print(json.dumps(d,indent=2));return d
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');c=a.parse_args();d=run(json.loads(P(c.case).read_text()));raise SystemExit(0 if d['converged'] else 3)
