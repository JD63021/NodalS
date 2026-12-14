#!/usr/bin/env python3
"""Independent FP64 BF3 wall force and physical momentum balance for DFG."""
import argparse,json,csv
from pathlib import Path
import numpy as np
from a1_reaction import LOCAL,topology,geometry,evaluate,rule,face_rule

def fields(X,U,P,mask,nu,N):
    # Evaluate P1+BF3 field and deviatoric molecular stress at per-cell barycentric coordinates.
    vol,g,metric,n,area,y=geometry(X); N=np.broadcast_to(N,(len(X),4)); amp=-20/27*np.einsum('efja,efa->ef',U[:,LOCAL],n)*mask
    u=np.einsum('ei,eia->ea',N,U); gu=np.einsum('eia,eib->eab',U,g)
    for f,(i,j,k) in enumerate(LOCAL):
        v=27*N[:,i]*N[:,j]*N[:,k]; grad=27*(N[:,j,None]*N[:,k,None]*g[:,i]+N[:,i,None]*N[:,k,None]*g[:,j]+N[:,i,None]*N[:,j,None]*g[:,k]); a=amp[:,f,None]*n[:,f];u+=a*v[:,None];gu+=a[:,:,None]*grad[:,None,:]
    div=np.trace(gu,axis1=1,axis2=2);p=np.einsum('ei,ei->e',N,P);stress=nu*(gu+gu.transpose(0,2,1)-2/3*div[:,None,None]*np.eye(3))-p[:,None,None]*np.eye(3)
    return u,div,stress

def collect(cfg,m,X,E,U,P,nut,full=False):
    if np.any(nut!=0):raise ValueError('A2 laminar requires exactly zero eddy viscosity')
    wf=m['wall_faces'];owners,inv,opp,mask=topology(E,wf);out={};nu=cfg['nu'];rho=cfg.get('density',1.)
    for i in range(0,len(owners),1024):
        ids=owners[i:i+1024];e=E[ids];d=evaluate(X[e],U[e],P[e],nut[e],mask[i:i+1024],nu,cfg['graddiv'],cfg['supg']);f=np.flatnonzero((inv>=i)&(inv<i+len(ids)));j=inv[f]-i
        for key,v in d.items():
            if key not in out:out[key]=np.empty((len(wf),)+v.shape[2:])
            out[key][f]=v[j,opp[f]]
    cylset={tuple(sorted(f)) for f in m['cylinder_faces']};cyl=np.array([tuple(sorted(f)) in cylset for f in wf]);assert cyl.sum()==len(cylset)
    a=out['area'];n=out['normal'];F=lambda t,s:rho*np.sum(a[s,None]*t[s],axis=0);normal=lambda key,s:F(out[key][:,None]*n,s);allw=np.ones(len(wf),bool)
    tang=F(out['shear'],cyl);react=normal('reaction',cyl);direct=normal('direct',cyl);gal=normal('reaction_no_stab',cyl);stab=normal('stabilization',cyl)
    qref=.5*rho*float(m['reference_bulk'])**2*float(m['diameter'])*float(m['span']);fr=react+tang;fd=direct+tang;fg=gal+tang
    res=dict(cd_reaction=float(fr[0]/qref),cl_reaction=float(fr[1]/qref),cd_direct=float(fd[0]/qref),cl_direct=float(fd[1]/qref),cd_galerkin=float(fg[0]/qref),cl_galerkin=float(fg[1]/qref),cd_normal=float(react[0]/qref),cd_tangential=float(tang[0]/qref),cd_stabilization=float(stab[0]/qref),cl_stabilization=float(stab[1]/qref),drag_error_pct=float(100*(fr[0]/qref/6.18533-1)),lift_absolute_error=float(fr[1]/qref-.009401),cylinder_reaction_N=fr.tolist(),cylinder_direct_N=fd.tolist(),cylinder_normal_N=react.tolist(),cylinder_shear_N=tang.tolist(),channel_reaction_N=(normal('reaction',~cyl)+F(out['shear'],~cyl)).tolist(),normal_rms=float(np.sqrt(np.average((out['reaction'][cyl]-out['direct'][cyl])**2,weights=a[cyl]))),cylinder_yplus_mean=float(np.average(out['yplus'][cyl],weights=a[cyl])),cylinder_yplus_max=float(out['yplus'][cyl].max()))
    # Also evaluate full physical stress, including the gradient-based shear,
    # separately from the direct-normal + imposed-shear comparison.
    fullstress=np.zeros((len(wf),3)); face_slip=np.zeros(len(wf))
    fsel=np.arange(len(wf)) if full else np.flatnonzero(cyl)
    for i in range(0,len(fsel),1024):
        fs=fsel[i:i+1024];idx=inv[fs];e=E[owners[idx]];o=opp[fs];fl=LOCAL[o];j=np.arange(len(e));XX=X[e];UU=U[e];PP=P[e];nf=n[fs]
        for bary,w in face_rule():
            N=np.zeros((len(e),4));N[j[:,None],fl]=bary;u,div,S=fields(XX,UU,PP,mask[idx],nu,N);fullstress[fs]-=w*np.einsum('eab,eb->ea',S,nf);ut=u-np.einsum('ea,ea->e',u,nf)[:,None]*nf;face_slip[fs]+=w*np.linalg.norm(ut,axis=1)
    fsd=F(fullstress,cyl);res.update(cd_full_direct=float(fsd[0]/qref),cl_full_direct=float(fsd[1]/qref),cylinder_full_direct_N=fsd.tolist(),cylinder_mean_tangential_slip=float(np.average(face_slip[cyl],weights=a[cyl])))
    if not full:return res,out,cyl
    # Physical balance on the whole channel. The inlet/outlet stress is evaluated
    # independently with molecular viscosity and the corrected velocity gradient.
    cellmask=np.zeros((len(E),4),bool);cellmask[owners]=mask;open_stress=np.zeros(3);open_conv=np.zeros(3);fluxes={}
    for name in ('inlet','outlet'):
        faces=m[name+'_faces']; oo,ii,op,_=topology(E,faces); total_flux=0.
        for i in range(0,len(faces),1024):
            sl=slice(i,i+1024);ids=oo[ii[sl]]; e=E[ids];o=op[sl];XX=X[e];UU=U[e];PP=P[e];_,_,_,nn,aa,_=geometry(XX);j=np.arange(len(e));nf=nn[j,o];af=aa[j,o];fl=LOCAL[o]
            for bary,w in face_rule():
                N=np.zeros((len(e),4));N[j[:,None],fl]=bary;u,div,S=fields(XX,UU,PP,cellmask[ids],nu,N);un=np.einsum('ij,ij->i',u,nf);total_flux+=w*np.dot(af,un);open_conv+=w*np.sum(af[:,None]*un[:,None]*u,axis=0);open_stress+=w*np.sum(af[:,None]*np.einsum('eab,eb->ea',S,nf),axis=0)
        fluxes[name]=float(total_flux)
    divcor=np.zeros(3)
    # Full polynomial velocity/divergence product, 4x3x3 rule sufficient for degree 5? use 4x4x4 here.
    for i in range(0,len(E),2048):
        e=E[i:i+2048];XX=X[e];UU=U[e];PP=P[e];mm=cellmask[i:i+len(e)];vol,g,*_=geometry(XX)
        # affine interior: integrate u div exactly without quadrature
        bulk=~mm.any(1);dv=np.einsum('eia,eia->e',UU,g);divcor+=np.sum(vol[bulk,None]*UU[bulk].mean(1)*dv[bulk,None],axis=0)
        if (~bulk).any():
            for N,w in rule(4,4,4):
                u,div,S=fields(XX[~bulk],UU[~bulk],PP[~bulk],mm[~bulk],nu,N);divcor+=w*np.sum(vol[~bulk,None]*div[:,None]*u,axis=0)
    wallconv=np.sum(a[:,None]*out['conv'],axis=0);wallforce=normal('reaction',allw)+F(out['shear'],allw);walldirect=normal('direct',allw)+F(out['shear'],allw)
    expected=rho*(open_stress-open_conv-wallconv+divcor);defect=wallforce-expected;defect_d=walldirect-expected;ub=-fluxes['inlet']/.41**2
    res.update(inlet_bulk_P1=ub,Re_actual=ub*.1/nu,cd_reaction_actual_bulk=float(fr[0]/(.5*rho*ub**2*.1*.41)),mass_flux_error_pct=100*(fluxes['outlet']/(-fluxes['inlet'])-1),wall_abs_flux_over_inlet=float(np.sum(a*out['leak'])/(-fluxes['inlet'])),wall_net_flux_over_inlet=float(np.sum(a*out['net'])/(-fluxes['inlet'])),wall_convective_momentum_N=(rho*wallconv).tolist(),open_stress_N=(rho*open_stress).tolist(),open_convective_momentum_N=(rho*open_conv).tolist(),advective_divergence_correction_N=(rho*divcor).tolist(),all_wall_force_N=wallforce.tolist(),physical_balance_expected_wall_N=expected.tolist(),physical_balance_defect_N=defect.tolist(),physical_balance_direct_defect_N=defect_d.tolist(),physical_balance_full_direct_defect_N=(F(fullstress,allw)-expected).tolist(),axial_balance_pct_total_wall=100*float(defect[0])/max(abs(wallforce[0]),1e-30),axial_balance_pct_cylinder_drag=100*float(defect[0])/max(abs(fr[0]),1e-30))
    return res,out,cyl

def post(run):
    run=Path(run);cfg=json.loads((run/'case.json').read_text());m=np.load(cfg['mesh']);cp=np.load(run/'checkpoint.npz');X,E,U,P,nut=[cp[k] for k in ('X','E','u','p','nut')];assert np.array_equal(X,m['X']) and np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1));s,d,cyl=collect(cfg,m,X,E,U,P,nut,True);s['iteration']=int(cp['it']);(run/'a2_forces.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2));wf=m['wall_faces'];np.savetxt(run/'a2_wall.csv',np.column_stack([X[wf].mean(1),cyl,d['normal'],d['area'],d['pressure'],d['reaction'],d['direct'],d['stabilization'],d['shear']]),delimiter=',',header='x,y,z,is_cylinder,nx,ny,nz,area,p_kin,normal_reaction_kin,normal_direct_kin,normal_stab_kin,shear_x_kin,shear_y_kin,shear_z_kin',comments='');return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();post(a.run)
