#!/usr/bin/env python3
"""T1: standalone constant-property P1 thermal transport on a frozen laminar pipe."""
import argparse, json, time, pathlib
from datetime import datetime
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

P=pathlib.Path
NQ=np.full((4,4),(5-np.sqrt(5))/20);np.fill_diagonal(NQ,(5+3*np.sqrt(5))/20)
MFACE=(np.ones((3,3))+np.eye(3))/12

def facegeom(X,F):
    cr=np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]])
    a=np.linalg.norm(cr,axis=1)/2
    return a,cr/(2*a[:,None])

def assemble(X,E,u,I,O,W,axis,alpha,q,rhocp,supg,form):
    n=len(X);J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1)
    V=abs(np.linalg.det(J))/6; inv=np.linalg.inv(J)
    grad=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),inv)
    ue=u[E]; wind=np.einsum('qi,eia->eqa',NQ,ue)
    adv=np.einsum('eqa,eia->eqi',wind,grad)
    div=np.einsum('eia,eia->e',ue,grad)
    # Centered vertex metric, invariant to permutations of tetrahedron vertices.
    G=(4**(1/3)) * np.einsum('eia,eib->eab',grad,grad) / 2
    tau=1/np.sqrt(np.einsum('eqa,eab,eqb->eq',wind,G,wind)+36*alpha**2*np.sum(G*G,axis=(1,2))[:,None])
    K=alpha*V[:,None,None]*np.einsum('eia,eja->eij',grad,grad)
    if form=='conservative':
        K-=V[:,None,None]/4*np.einsum('eqi,qj->eij',adv,NQ)
        strong=adv+div[:,None,None]*NQ[None,:,:]
    elif form=='advective':
        K+=V[:,None,None]/4*np.einsum('qi,eqj->eij',NQ,adv)
        strong=adv
    else:raise ValueError('transport_form must be conservative or advective')
    K+=supg*V[:,None,None]/4*np.einsum('eq,eqi,eqj->eij',tau,adv,strong)
    rows=np.repeat(E,4,axis=1).ravel();cols=np.tile(E,(1,4)).ravel();vals=K.ravel()
    if form=='conservative':
        # Degree-three triangle rule integrates u_n*N_i*N_j exactly.
        N=np.vstack(([1/3]*3,np.roll([.6,.2,.2],0),np.roll([.6,.2,.2],1),np.roll([.6,.2,.2],2)))
        w=np.array([-27,25,25,25])/48; area,_=facegeom(X,O)
        un=(u[O]@axis)@N.T
        Ko=area[:,None,None]*np.einsum('q,fq,qi,qj->fij',w,un,N,N)
        rows=np.r_[rows,np.repeat(O,3,axis=1).ravel()];cols=np.r_[cols,np.tile(O,(1,3)).ravel()];vals=np.r_[vals,Ko.ravel()]
    A=coo_matrix((vals,(rows,cols)),shape=(n,n)).tocsr();A.sort_indices()
    wa,_=facegeom(X,W);rhs=np.bincount(W.ravel(),weights=np.repeat(wa*q/rhocp/3,3),minlength=n)
    return A,rhs,grad,V,div

def latest(prefix):
    runs=sorted((p for p in P(prefix).parent.glob(P(prefix).name+'_*') if (p/'result.json').exists() and (p/'checkpoint.npz').exists()),key=lambda p:p.name)
    if not runs:raise FileNotFoundError('No completed flow run for '+prefix)
    return runs[-1]

def gpu_bic(A,b,rtol,cap):
    # Reuse the published GPU BiCGStab, without allocating a Native flow object.
    import ctypes as ct
    from run_pipe import Desc,desc,arr,ptr,P as VP
    lib=ct.CDLL(str(P(__file__).resolve().parent/'build/librans_full32.so'))
    if not lib.rans_is_cuda():raise RuntimeError('GPU library is not a CUDA build')
    lib.rans_bic.argtypes=[Desc,VP,VP,VP,ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),VP,ct.c_int];lib.rans_bic.restype=ct.c_int
    keep=[];d=desc(A,keep);diag=arr(A.diagonal());b=arr(b);y=np.zeros_like(b);it=ct.c_int();rel=ct.c_double();msg=ct.create_string_buffer(1024)
    if np.any(diag<=0):raise RuntimeError('nonpositive temperature diagonal')
    if lib.rans_bic(d,ptr(diag),ptr(b),ptr(y),rtol,cap,ct.byref(it),ct.byref(rel),msg,1024):raise RuntimeError(msg.value.decode())
    return y,it.value

def sections(m,X,u,theta,axis,D,q,k):
    ids,tri,area,s=[m[x] for x in ('section_nodes','section_tri','section_area','section_s')]
    edges=np.sort(np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1);ed,c=np.unique(edges,axis=0,return_counts=True);ed=ed[c==1]
    un=(u@axis)[ids][:,tri];tt=theta[ids][:,tri]
    Q=np.einsum('f,sfi->s',area,un)/3
    Tb=np.einsum('f,sfi,ij,sfj->s',area,un,MFACE,tt)/Q
    xe=X[ids[0]][ed];ell=np.linalg.norm(xe[:,1]-xe[:,0],axis=1)
    Tw=np.einsum('f,sfi->s',ell,theta[ids][:,ed])/(2*ell.sum())
    delta=Tw-Tb;Nu=np.divide(q*D,k*delta,out=np.full_like(delta,np.nan),where=abs(delta)>1e-14)
    return s,Q,Tb,Tw,Nu

def write_vtu(path,X,E,u,p,T):
    # ASCII is deliberately simple and ParaView-compatible.
    import xml.etree.ElementTree as ET
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian');piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(X)),NumberOfCells=str(len(E)))
    def add(parent,name,a,typ='Float64'):
        d=ET.SubElement(parent,'DataArray',type=typ,Name=name,NumberOfComponents=str(a.shape[1] if a.ndim==2 else 1),format='ascii');d.text=' '.join(map(str,a.ravel()))
    pt=ET.SubElement(piece,'PointData',Scalars='T',Vectors='U');add(pt,'T',T);add(pt,'U',u);add(pt,'p_kinematic',p);add(ET.SubElement(piece,'Points'),'Points',X);cells=ET.SubElement(piece,'Cells');add(cells,'connectivity',E,'Int32');add(cells,'offsets',4*np.arange(1,len(E)+1),'Int32');add(cells,'types',np.full(len(E),10),'UInt8');ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

def run(cfg):
    start=time.perf_counter();flow=P(cfg['flow_run']) if cfg.get('flow_run') else latest(cfg['flow_prefix']);fr=json.loads((flow/'result.json').read_text());fc=json.loads((flow/'case.json').read_text())
    if not fr.get('converged') or fr.get('diverged'):raise ValueError('Select a converged laminar flow checkpoint')
    with np.load(flow/'checkpoint.npz') as d:X,E,u,p,nut=[d[x] for x in ('X','E','u','p','nut')]
    if np.max(abs(nut))>1e-15:raise ValueError('T1 is laminar only')
    with np.load(fc['mesh']) as f:m={k:f[k] for k in f.files}
    if not np.array_equal(X,m['X']) or not np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1)):raise ValueError('flow mesh mismatch')
    I,O,W=[m[x] for x in ('inlet_faces','outlet_faces','wall_faces')];axis=m['axis']/np.linalg.norm(m['axis']);D=float(m['diameter']);rho=float(fc.get('density',1));cp=float(cfg['cp']);Pr=float(cfg['Pr']);alpha=float(fc['nu'])/Pr;k=rho*cp*alpha;q=float(cfg['wall_heat_flux']);Tin=float(cfg['inlet_temperature']);form=cfg.get('transport_form','conservative');supg=float(cfg.get('supg',1))
    if min(cp,Pr,rho,alpha,q)<=0:raise ValueError('positive thermal properties and heating flux required')
    t=time.perf_counter();A,b,grad,V,div=assemble(X,E,u,I,O,W,axis,alpha,q,rho*cp,supg,form);assembly_s=time.perf_counter()-t
    fixed=np.unique(I);free=np.setdiff1d(np.arange(len(X)),fixed);M=A[free][:,free].tocsr();rhs=b[free];theta=np.zeros(len(X));t=time.perf_counter();solver=cfg.get('linear_solver','direct_lu')
    if solver=='direct_lu':theta[free]=spsolve(M,rhs);its=1
    elif solver=='gpu_bicgstab':theta[free],its=gpu_bic(M,rhs,float(cfg.get('linear_rtol',1e-10)),int(cfg.get('linear_maxiter',2000)))
    else:raise ValueError('unknown thermal solver')
    solve_s=time.perf_counter()-t;res=A@theta-b;rel=float(np.linalg.norm(res[free])/np.linalg.norm(rhs));s,Q,Tb,Tw,Nu=sections(m,X,u,theta,axis,D,q,k);L=float(s[-1]-s[0]);sel=(s>=s[0]+.6*L)&(s<=s[0]+.8*L);slope=float(np.polyfit(s[sel],Tb[sel],1)[0]);wa,_=facegeom(X,W);heat=q*wa.sum();adv=rho*cp*(Q[-1]*Tb[-1]-Q[0]*Tb[0]);reaction=rho*cp*res[fixed].sum();mass_defect_heat=float(rho*cp*np.sum(V*div*theta[E].mean(1)));gradT=np.einsum('ei,eia->ea',theta[E],grad)
    # Recover conductive flux independently from adjacent P1 element gradients.
    ends={tuple(sorted(f)): (j,sign) for j,(faces,sign) in enumerate(((I,-1),(O,1))) for f in faces};end_flux=[0.,0.]
    for local in ([1,2,3],[0,2,3],[0,1,3],[0,1,2]):
        f=E[:,local];pick=np.flatnonzero(np.isin(f,np.unique(np.r_[I.ravel(),O.ravel()])).all(1))
        for e in pick:
            key=tuple(sorted(f[e]));item=ends.get(key)
            if item is not None:
                j,sign=item;a,_=facegeom(X,f[e:e+1]);end_flux[j]+=float(-k*a[0]*sign*(gradT[e]@axis))
    # Exact profile comparison at a developed section, using nodal values.
    j=int(np.argmin(abs(s-(s[0]+.7*L))));ids=m['section_nodes'][j];center=np.average(X[I].mean(1),axis=0,weights=facegeom(X,I)[0]);xx=X[ids]-center;r=np.linalg.norm(xx-np.outer(xx@axis,axis),axis=1);ref=q*D/(2*k)*(.75-(2*r/D)**2+.25*(2*r/D)**4);err=np.sqrt(np.mean((Tw[j]-theta[ids]-ref)**2))/ (q*D/k/(48/11))
    out=P(cfg['output']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    result=dict(flow_run=str(flow),solver=solver,transport_form=form,Re=fr['Re'],Pr=Pr,alpha=alpha,conductivity=k,Nu_exact=48/11,Nu_mean_30_40D=float(np.mean(Nu[sel])),Nu_error_pct=float(100*(np.mean(Nu[sel])/(48/11)-1)),Nu_at_35D=float(Nu[j]),radial_profile_nodal_RMS_pct=float(100*err),Tb_out_K=float(Tin+Tb[-1]),Tw_out_K=float(Tin+Tw[-1]),bulk_slope_K_m=slope,wall_heat_W=float(heat),advective_heat_W=float(adv),inlet_dirichlet_reaction_W=float(reaction),discrete_energy_imbalance_pct=float(100*(adv-heat-reaction-(mass_defect_heat if form=="advective" else 0.))/heat),advective_form_mass_defect_W=mass_defect_heat,physical_energy_imbalance_with_reaction_pct=float(100*(adv-heat-reaction)/heat),bulk_slope_reference_polygon_K_m=float(heat/(L*rho*cp*Q[0])),T_min_K=float(Tin+theta.min()),T_max_K=float(Tin+theta.max()),direct_inlet_outward_conduction_W=end_flux[0],direct_outlet_outward_conduction_W=end_flux[1],direct_energy_imbalance_pct=float(100*(adv+sum(end_flux)-heat)/heat),linear_residual=rel,linear_iterations=its,assembly_s=assembly_s,solve_s=solve_s,seconds=time.perf_counter()-start,converged=bool(np.isfinite(theta).all() and rel<=max(1e-8,10*cfg.get('linear_rtol',1e-10))))
    (out/'result.json').write_text(json.dumps(result,indent=2));(out/'case.json').write_text(json.dumps(cfg,indent=2));np.savez(out/'temperature.npz',X=X,E=E,u=u,p=p,T=Tin+theta,r=r,Tw_minus_T=Tw[j]-theta[ids],profile_exact=ref);np.savetxt(out/'sections.csv',np.c_[(s-s[0])/D,Q,Tin+Tb,Tin+Tw,Nu],delimiter=',',header='x_D,Q,Tb_K,Tw_K,Nu',comments='');write_vtu(out/'thermal.vtu',X,E,u,p,Tin+theta);print('OUTPUT',out);print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');c=a.parse_args();r=run(json.loads(P(c.case).read_text()));raise SystemExit(0 if r['converged'] else 3)
