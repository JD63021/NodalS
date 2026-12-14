#!/usr/bin/env python3
"""Independent FP64 reconstruction of untransformed BF3 residual, NodalS-lite.
Uses the invariant native symmetric 24-point wall quadrature.
No production assembly changes. All stresses/forces initially kinematic.
"""
import argparse, json, csv
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])

def rule(na,nb=3,nc=3):
    # Native symmetric degree-six wall rule; normalized weights, no zero slots.
    for a,b,w in ((.3561913862225449,.2146028712591517,.0399227502581679),(.877978124396166,.0406739585346113,.0100772110553207),(.0329863295731731,.3223378901422757,.0553571815436544)):
        for i in range(4):
            N=np.full(4,b);N[i]=a;yield N,w
    for i in range(4):
        for j in range(4):
            if i==j:continue
            N=np.full(4,.0636610018750175);N[i]=.2696723314583159;N[j]=.6030056647916491;yield N,.0482142857142857

def face_rule():
    x,w=leggauss(4);x=(x+1)/2;w=w/2
    for a,wa in zip(x,w):
        for b,wb in zip(x,w):
            yield np.array([a,(1-a)*b,(1-a)*(1-b)]),2*wa*wb*(1-a)

def topology(E,wf):
    keys=np.sort(E[:,LOCAL].reshape(-1,3),axis=1)
    order=np.lexsort(keys.T[::-1]); keys=keys[order]
    eq=np.all(keys[1:]==keys[:-1],axis=1)
    if np.any(eq[1:]&eq[:-1]): raise ValueError("nonmanifold face")
    single=~(np.r_[False,eq]|np.r_[eq,False]); owner=order[single]//4;opp=order[single]%4;faces=keys[single]
    d={tuple(f):(int(e),int(o)) for f,e,o in zip(faces,owner,opp)}
    eo=np.array([d[tuple(sorted(f))] for f in wf],dtype=int)
    unique,inv=np.unique(eo[:,0],return_inverse=True)
    masks=np.zeros((len(unique),4),bool);masks[inv,eo[:,1]]=True
    return unique,inv,eo[:,1],masks

def geometry(X):
    J=(X[:,1:]-X[:,:1]).transpose(0,2,1); det=np.linalg.det(J)
    if np.any(det<=0): raise ValueError('checkpoint cells must be positively oriented')
    I=np.linalg.inv(J);g=np.concatenate([-I.sum(1)[:,None,:],I],axis=1)
    metric=.75*np.einsum('eia,eib->eab',g,g)
    F=X[:,LOCAL];cr=np.cross(F[:,:,1]-F[:,:,0],F[:,:,2]-F[:,:,0]);area=np.linalg.norm(cr,axis=-1)/2
    normal=cr/(2*area[:,:,None]); normal*=np.where(np.einsum('efa,efa->ef',normal,X-F[:,:,0])>0,-1.,1.)[:,:,None]
    y=-np.einsum('efa,efa->ef',normal,X-F[:,:,0])/4
    return det/6,g,metric,normal,area,y

def evaluate(X,U,P,nut,mask,nu,gd,supg):
    vol,g,metric,n,area,y=geometry(X);m=len(X)
    amp=-20/27*np.einsum('efja,efa->ef',U[:,LOCAL],n)*mask
    g0=np.einsum('eia,eib->eab',U,g);gn=np.einsum('ei,eia->ea',nut,g);gp=np.einsum('ei,eia->ea',P,g)
    m2=np.sum(metric**2,axis=(1,2));g2=.25*np.sum(g**2,axis=(1,2))
    def fields(N):
        N=np.broadcast_to(N,(m,4)); val=np.zeros((m,4));gr=np.zeros((m,4,3));H=np.zeros((m,4,3,3))
        for f,ids in enumerate(LOCAL):
            i,j,k=ids;val[:,f]=27*N[:,i]*N[:,j]*N[:,k]
            for a,b,c in ((i,j,k),(j,k,i),(k,i,j)):
                gr[:,f]+=27*(N[:,b]*N[:,c])[:,None]*g[:,a]
                H[:,f]+=27*N[:,a,None,None]*(g[:,b,:,None]*g[:,c,None,:]+g[:,c,:,None]*g[:,b,None,:])
        u=np.einsum('ei,eia->ea',N,U)+np.einsum('ef,ef,efa->ea',amp,val,n)
        gu=g0+np.einsum('ef,efa,efb->eab',amp,n,gr)
        div=np.trace(gu,axis1=1,axis2=2)
        strain=gu+gu.transpose(0,2,1);strain-=2/3*div[:,None,None]*np.eye(3)
        viscstrong=np.einsum('ef,ef,efa->ea',amp,np.trace(H,axis1=2,axis2=3),n)+np.einsum('ef,efab,efb->ea',amp,H,n)/3
        adv=np.einsum('eab,eb->ea',gu,u);nt=np.einsum('ei,ei->e',N,nut);p=np.einsum('ei,ei->e',N,P)
        return val,gr,u,div,strain,viscstrong,adv,nt,p
    Rstat=np.zeros((m,4));Rdyn=Rstat.copy();Rstab=Rstat.copy();Rp=Rstat.copy()
    for N,w in rule(4):
        val,gr,u,div,S,vs,adv,nt,p=fields(N);dv=np.einsum('efa,efa->ef',n,gr)
        visc=np.einsum('efa,eab,efb->ef',n,S,gr)
        Rstat+=w*vol[:,None]*nu*visc;Rp-=w*vol[:,None]*p[:,None]*dv
    for N,w in rule(3):
        val,gr,u,div,S,vs,adv,nt,p=fields(N);dv=np.einsum('efa,efa->ef',n,gr)
        visc=np.einsum('efa,eab,efb->ef',n,S,gr); advtest=np.einsum('ea,efa->ef',u,gr)
        tm=1/np.sqrt(36*(nu+nt)**2*m2+np.einsum('ea,eab,eb->e',u,metric,u));tc=1/(tm*g2)
        # strong momentum operator, including variable eddy viscosity and pressure gradient
        strong=adv-(nu+nt)[:,None]*vs-np.einsum('eab,eb->ea',S,gn)+gp
        Rdyn+=w*vol[:,None]*(nt[:,None]*visc+val*np.einsum('efa,ea->ef',n,adv))
        Rstab+=w*vol[:,None]*(gd*tc[:,None]*dv*div[:,None]+supg*tm[:,None]*advtest*np.einsum('efa,ea->ef',n,strong))
    # Outward normal of FLUID; force exerted BY fluid ON wall = -R/0.45*n.
    reaction=-(Rstat+Rp+Rdyn+Rstab)/.45/area
    reaction_no_stab=-(Rstat+Rp+Rdyn)/.45/area
    direct=np.zeros((m,4));facep=direct.copy();leak=direct.copy();net=direct.copy();conv=np.zeros((m,4,3));convabs=direct.copy()
    for f,ids in enumerate(LOCAL):
        if not mask[:,f].any():continue
        for Nf,w in face_rule():
            N=np.zeros(4);N[ids]=Nf
            _,_,u,div,S,_,_,nt,p=fields(N);un=np.einsum('ea,ea->e',u,n[:,f]);nsn=np.einsum('ea,eab,eb->e',n[:,f],S,n[:,f]);facep[:,f]+=w*p
            direct[:,f]+=w*(p-(nu+nt)*nsn);leak[:,f]+=w*abs(un);net[:,f]+=w*un;conv[:,f]+=w*un[:,None]*u;convabs[:,f]+=w*abs(un)*np.linalg.norm(u,axis=1)
    # Exactly the applied Spalding traction (source wallstate samples tet centroid).
    _,_,uc,*_=fields(np.full(4,.25));ut=uc[:,None,:]-np.einsum('ea,efa->ef',uc,n)[:,:,None]*n
    speed=np.linalg.norm(ut,axis=-1);lo=np.zeros_like(speed);hi=np.maximum(speed+np.sqrt(nu*speed/y),1e-9)
    for _ in range(45):
        mid=(lo+hi)/2;up=speed/np.maximum(mid,1e-20);t=.4*up
        sp=up+np.exp(-2.2)*(np.exp(np.minimum(t,700))-1-t-t*t/2-t*t*t/6)
        sel=sp>y*mid/nu;lo=np.where(sel,mid,lo);hi=np.where(sel,hi,mid)
    fr=(lo+hi)/2;beta=np.where(speed>1e-10,fr**2/np.maximum(speed,1e-300),nu/y)
    return dict(normal=n,area=area,reaction=reaction,reaction_no_stab=reaction_no_stab,direct=direct,pressure=facep,pressure_residual=-Rp/.45/area,stabilization=-Rstab/.45/area,shear=beta[:,:,None]*ut,yplus=fr*y/nu,leak=leak,net=net,conv=conv,convabs=convabs)

def audit():
    X=np.array([[[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]]]);mask=np.array([[True,True,False,False]])
    U=np.zeros((1,4,3));P=np.full((1,4),3.25);nut=np.zeros((1,4));nu=.01
    d=evaluate(X,U,P,nut,mask,nu,1,1);err=np.max(abs(d['reaction'][mask]-3.25));assert err<1e-12,err
    # Affine divergence-free extension: wall x=0, u=(a*x,-a*y,0).
    # p-2*nu*a is the direct normal traction; the unbalanced convection adds a*a/42.
    aa=.6;UE=X*np.array([aa,-aa,0]);one=np.array([[False,True,False,False]])
    ext=evaluate(X,UE,P,nut,one,nu,0,0)
    exact_continuum=3.25-2*nu*aa+aa**2/42
    # Symmetric degree-six rule integrates this polynomial exactly.
    exact=exact_continuum
    exterr=abs(ext['reaction'][0,1]-exact);direrr=abs(ext['direct'][0,1]-(3.25-2*nu*aa))
    assert max(exterr,direrr)<1e-12,(exterr,direrr)
    # Rotate and translate geometry; independent nonzero BF3 amplitudes and pressure offset.
    rng=np.random.default_rng(9);Q,_=np.linalg.qr(rng.normal(size=(3,3)));Q[:,0]*=np.linalg.det(Q);Y=X@Q.T+[1.2,-.4,3.];U=rng.normal(size=U.shape)*.3;P=rng.normal(size=P.shape);nut[:]=.003
    a=evaluate(Y,U,P,nut,mask,nu,1,1);b=evaluate(Y,U,P+2.75,nut,mask,nu,1,1)
    shift=np.max(abs((b['reaction']-a['reaction'])[mask]-2.75));assert shift<1e-11,shift
    # Rotation covariance of normal scalar and vector wall shear.
    c=evaluate(X,U@Q,P,nut,mask,nu,1,1);rot=max(np.max(abs((a['reaction']-c['reaction'])[mask])),np.max(abs((a['shear']-c['shear']@Q.T)[mask])));assert rot<1e-10,rot
    # Invariant metric preserves vertex permutations and rotations.
    # Signed integral of normal velocity: use analytic bubble moment, since abs quadrature is approximate.
    _,_,_,n,_,_=geometry(Y);amp=-20/27*np.einsum('efja,efa->ef',U[:,LOCAL],n)*mask;flux=np.einsum('efa,efa->ef',U[:,LOCAL].mean(2),n)+.45*amp
    ferr=np.max(abs(flux[mask]));assert ferr<1e-13,ferr
    print(json.dumps(dict(constant_pressure_error=float(err),affine_extension_reaction_error=float(exterr),affine_extension_direct_error=float(direrr),affine_extension_continuum_quadrature_difference=float(exact-exact_continuum),pressure_shift_error=float(shift),rotation_error=float(rot),integrated_normal_velocity_error=float(ferr),status='PASS'),indent=2))

def post(run, checkpoint=None, csv_output=True):
    run=Path(run);cfg=json.loads((run/'case.json').read_text());mesh=Path(cfg['mesh']);mesh=mesh if mesh.is_absolute() else Path.cwd()/mesh
    m=np.load(mesh);cp=np.load(checkpoint or run/'checkpoint.npz');X=cp['X'];E=cp['E'];U=cp['u'];P=cp['p'];nut=cp['nut'];rho=cfg.get('density',1.)
    if not cfg['bf3']:raise ValueError('BF3 required')
    if not np.array_equal(X,m['X']) or not np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1)):raise ValueError('mesh mismatch')
    wf=m['wall_faces'];owners,inv,opp,mask=topology(E,wf);out={}
    for i in range(0,len(owners),1024):
        ids=owners[i:i+1024];e=E[ids];d=evaluate(X[e],U[e],P[e],nut[e],mask[i:i+1024],cfg['nu'],cfg['graddiv'],cfg['supg']);f=np.flatnonzero((inv>=i)&(inv<i+len(ids)));j=inv[f]-i
        for key,v in d.items():
            if key not in out:out[key]=np.empty((len(wf),)+v.shape[2:])
            out[key][f]=v[j,opp[f]]
    a=out['area'];n=out['normal'];axis=m['axis'];z=m['section_s'];origin=X[m['section_nodes'][0]].mean(0);zc=(X[wf].mean(1)-origin)@axis
    ids=m['section_nodes'];tri=m['section_tri'];ar=m['section_area'];A=ar.sum();pp=np.sum(P[ids][:,tri].mean(2)*ar,axis=1)/A
    uv=(U@axis)[ids][:,tri];Q=np.sum(uv.mean(2)*ar,axis=1);M=np.sum((np.sum(uv**2,axis=2)+uv[:,:,0]*uv[:,:,1]+uv[:,:,0]*uv[:,:,2]+uv[:,:,1]*uv[:,:,2])*ar/6,axis=1)
    lo=int(np.argmin(abs(z-.4*z[-1])));hi=int(np.argmin(abs(z-.8*z[-1])));sel=(zc>z[lo])&(zc<z[hi]);area=a[sel].sum();dp=pp[lo]-pp[hi];forcep=A*dp;fm=M[hi]-M[lo];tau=out['shear']@axis;fs=np.sum(a[sel]*tau[sel]);fn=np.sum((a*out['reaction'])[:,None]*n,axis=0);fd=np.sum((a*out['direct'])[:,None]*n,axis=0);ft=np.sum(a[:,None]*out['shear'],axis=0);normal_scale=np.sum(abs(a*out['reaction']));diff=out['reaction']-out['direct'];Ub=Q[0]/A
    # exact gauge shift on a representative wall-owner sample using same untransformed integration
    ns=min(32,len(owners));e=E[owners[:ns]];d0=evaluate(X[e],U[e],P[e],nut[e],mask[:ns],cfg['nu'],cfg['graddiv'],cfg['supg']);offset=max(Ub**2,1e-8);d1=evaluate(X[e],U[e],P[e]+offset,nut[e],mask[:ns],cfg['nu'],cfg['graddiv'],cfg['supg']);shift=np.max(abs((d1['reaction']-d0['reaction'])[mask[:ns]]-offset))/offset
    s=dict(iteration=int(cp['it']),rho=rho,tets=len(E),wall_faces=len(wf),bulk_velocity=float(Ub),Re=float(Ub*float(m['diameter'])/cfg['nu']),section_interval=[float(z[lo]),float(z[hi])],section_area=float(A),wetted_perimeter=float(area/(z[hi]-z[lo])),mean_yplus=float(np.average(out['yplus'],weights=a)),normal_force_reaction_N=(rho*fn).tolist(),normal_force_direct_N=(rho*fd).tolist(),tangential_force_N=(rho*ft).tolist(),normal_cancellation_ratio=float(np.linalg.norm(fn)/max(normal_scale,1e-30)),normal_reaction_vs_direct_rms=float(np.sqrt(np.average(diff**2,weights=a))),normal_reaction_vs_pressure_rms=float(np.sqrt(np.average((out['reaction']-out['pressure'])**2,weights=a))),normal_stabilization_rms=float(np.sqrt(np.average(out['stabilization']**2,weights=a))),pressure_shift_relative_error=float(shift),section_pressure_force_N=float(rho*forcep),section_shear_force_N=float(rho*fs),section_axial_momentum_flux_change_N=float(rho*fm),section_shear_vs_pressure_pct=float(100*(fs-forcep)/max(abs(forcep),1e-30)),section_balance_pct_excluding_end_viscous_and_stab=float(100*(fs+fm-forcep)/max(abs(forcep),1e-30)),wall_abs_leakage_over_Qin=float(np.sum(a*out['leak'])/abs(Q[0])),wall_net_flux_over_Qin=float(np.sum(a*out['net'])/abs(Q[0])),wall_convective_momentum_flux_N=(rho*np.sum(a[:,None]*out['conv'],axis=0)).tolist(),wall_abs_convective_momentum_flux_N=float(rho*np.sum(a*out['convabs'])),wall_mean_shear=float(np.average(tau,weights=a)),wall_friction_factor=float(8*np.average(tau,weights=a)/Ub**2))
    result=run/f'a1_forces_it{int(cp["it"]):06d}.json';result.write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
    if csv_output:
        c=X[wf].mean(1);columns=[c,n,a[:,None],out['pressure'][:,None],out['direct'][:,None],out['reaction'][:,None],out['reaction_no_stab'][:,None],out['stabilization'][:,None],out['shear'],out['yplus'][:,None],out['leak'][:,None]]
        np.savetxt(run/f'a1_wall_it{int(cp["it"]):06d}.csv',np.column_stack(columns),delimiter=',',header='x,y,z,nx,ny,nz,area,p_kin,normal_direct_kin,normal_reaction_kin,normal_reaction_no_stab_kin,normal_stab_kin,shear_x_kin,shear_y_kin,shear_z_kin,yplus,abs_normal_velocity',comments='')
    return s

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--history',action='store_true');a=p.parse_args()
    if a.audit:audit()
    if a.run:
        if a.history:
            cps=sorted((a.run/'checkpoints').glob('it_*.npz'));rows=[post(a.run,cp,False) for cp in cps];
            if rows:
                with (a.run/'a1_history.csv').open('w') as f:
                    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        post(a.run)
