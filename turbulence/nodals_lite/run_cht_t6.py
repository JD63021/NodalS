#!/usr/bin/env python3
"""T6: dimensional monolithic, conforming P1 fluid-solid CHT, frozen laminar velocity."""
import argparse,json,time,warnings
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve,MatrixRankWarning
from laminar_mesh import generate
from run_temperature import assemble,facegeom,sections,NQ
from run_solid_t5 import orient,assemble_conduction,topology,write_vtu
P=Path

def shell(m,thickness,nr):
    Xf,E=m['X'],m['E']; ids=m['section_nodes']; ns=ids.shape[1]; nz=len(ids)-1
    R=float(m['diameter'])/2; r=np.linalg.norm(Xf[ids[0],:2],axis=1); ring=np.flatnonzero(np.isclose(r,R,rtol=1e-10)); ring=ring[np.argsort(np.arctan2(Xf[ring,1],Xf[ring,0]))]
    nf=len(Xf); nw=len(ring); X=[Xf]; layers=[ids[:,ring]]
    for j in range(1,nr+1):
        xx=Xf[ids[:,ring]].copy();xx[:,:,:2]*=(R+thickness*j/nr)/R
        layers.append(np.arange(nf+(j-1)*(nz+1)*nw,nf+j*(nz+1)*nw).reshape(nz+1,nw));X.append(xx.reshape(-1,3))
    X=np.concatenate(X);wall={tuple(f) for f in np.sort(m['wall_faces'],axis=1)};parts=[]
    # Select each prism diagonal from the actual fluid wall triangulation, not node numbering.
    for z in range(nz):
        for j in range(nw):
            l=j;h=(j+1)%nw;a,b=layers[0][z,[l,h]];A,B=layers[0][z+1,[l,h]]
            if tuple(sorted((a,b,B))) not in wall:l,h=h,l
            a,b=layers[0][z,[l,h]];A,B=layers[0][z+1,[l,h]]
            if tuple(sorted((a,b,B))) not in wall or tuple(sorted((a,A,B))) not in wall:raise ValueError('Unsupported fluid wall triangulation')
            for k in range(nr):
                a,b=layers[k][z,[l,h]];c,d=layers[k+1][z,[l,h]];A,B=layers[k][z+1,[l,h]];C,D=layers[k+1][z+1,[l,h]]
                for i,jj,t,I,J,T in [(a,b,d,A,B,D),(a,c,d,A,C,D)]:parts.extend(((i,jj,t,T),(i,jj,J,T),(i,I,J,T)))
    Es=orient(X,np.array(parts));Eall=np.vstack((E,Es));region=np.r_[np.zeros(len(E),int),np.ones(len(Es),int)]
    F,owner,opp,ext,inter=topology(Eall,region)
    if {tuple(f) for f in F[inter]}!=wall:raise ValueError('Interface mismatch: shell is not conforming')
    # Reject any unpaired interior faces, including cracks within shell.
    z=X[F[ext],2];rr=np.linalg.norm(X[F[ext],:2],axis=2);tol=1e-9
    if not np.all(np.all(abs(z-Xf[:,2].min())<tol,axis=1)|np.all(abs(z-Xf[:,2].max())<tol,axis=1)|np.all(abs(rr-(R+thickness))<tol,axis=1)):raise ValueError('Unexpected exterior face (crack)')
    return X,Eall,region,F,owner,opp,ext,inter

def inlet_advection(X,u,I):
    N=np.vstack(([1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]));w=np.array([-27,25,25,25])/48
    a,_=facegeom(X,I);un=-(u[I,2]@N.T);K=a[:,None,None]*np.einsum('q,fq,qi,qj->fij',w,un,N,N)
    return coo_matrix((K.ravel(),(np.repeat(I,3,axis=1).ravel(),np.tile(I,(1,3)).ravel())),shape=(len(X),len(X))).tocsr()

def run_one(c,m,u,nu,rho,mode,out,label,level):
    start=time.perf_counter();Xf,Ef=m['X'],m['E'];nf=len(Xf);ne=len(Ef);R=float(m['diameter'])/2;D=2*R;L=np.ptp(Xf[:,2]);Ro=R+c['solid_thickness_m'];ks=c['solid_material']['conductivity_W_mK'];qv=c['heat_generation_W_m3'];cp=c['fluid_cp'];rhocp=rho*cp;alpha=nu/c['Pr'];kf=rhocp*alpha;Tin=c['inlet_temperature'];Ub=c['bulk_velocity'];supg=c['supg'];
    if min(ks,qv,cp,rho,alpha,Ub,Ro-R)<=0:raise ValueError('positive properties required')
    X,E,region,F,owner,opp,ext,inter=shell(m,Ro-R,int(c['solid_radial_cells'])*level);n=len(X);Es=E[ne:];I,O,W=[m[k] for k in ('inlet_faces','outlet_faces','wall_faces')];axis=np.array([0.,0.,1.]);
    t=time.perf_counter();Af,bf,gf,Vf,div=assemble(Xf,Ef,u,I,O,W,axis,alpha,0,rhocp,supg,'conservative');Af=(Af+inlet_advection(Xf,u,I))*rhocp;bf*=rhocp
    Af=Af.tocoo();Af=coo_matrix((Af.data,(Af.row,Af.col)),shape=(n,n)).tocsr();bf=np.pad(bf,(0,n-nf))
    As,bs,_,_,gs,Vs=assemble_conduction(X,Es,np.zeros(len(Es),int),[ks],[qv]);
    qi=qv*(Ro*Ro-R*R)/(2*R);slope=2*qi/(rhocp*Ub*R);Nu_ref=48/11
    def exact(xx):
        r=np.linalg.norm(xx[...,:2],axis=-1);z=xx[...,2]-Xf[:,2].min();rr=np.maximum(r,R);x=r/R
        ti=qi*D/(kf*Nu_ref)+slope*z
        return ti+np.where(r<=R,-qi*R/kf*(.75-x*x+.25*x**4),qv/(2*ks)*(Ro*Ro*np.log(rr/R)-(rr*rr-R*R)/2))
    z=X[:,2];left=np.isclose(z,z.min());right=np.isclose(z,z.max());theta=np.zeros(n);end_f=0.;end_s=0.
    if mode=='developed_exact':
        fixed=np.flatnonzero(left);theta[fixed]=exact(X[fixed]);end=ext[np.all(right[F[ext]],axis=1)]
        for mat,b,k in [(0,bf,kf),(1,bs,ks)]:
            f=F[end[region[owner[end]]==mat]];a,_=facegeom(X,f);load=k*slope*a
            b+=np.bincount(f.ravel(),weights=np.repeat(load/3,3),minlength=n)
            if mat==0:end_f=float(load.sum())
            else:end_s=float(load.sum())
    elif mode=='physical':fixed=np.unique(I)
    else:raise ValueError(mode)
    A=Af+As;b=bf+bs;free=np.setdiff1d(np.arange(n),fixed);rhs=b[free]-A[free]@theta;assembly=time.perf_counter()-t;t=time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('error',MatrixRankWarning);theta[free]=spsolve(A[free][:,free].tocsc(),rhs)
    solve=time.perf_counter()-t;rf=Af@theta-bf;rs=As@theta-bs;res=rf+rs;rel=float(np.linalg.norm(res[free])/max(np.linalg.norm(rhs),1e-30))
    # Regional interface reactions exclude shared inlet Dirichlet nodes; these are reported separately.
    ii=np.unique(F[inter]);iff=np.setdiff1d(ii,fixed);fixed_i=np.intersect1d(ii,fixed);transfer=float(rf[iff].sum());solid_out=float(-rs[iff].sum());heat=float(qv*Vs.sum());
    s,Q,Tb,Tw,_=sections(m,Xf,u,theta[:nf],axis,D,1.,kf);adv=float(rhocp*(Q[-1]*Tb[-1]-Q[0]*Tb[0]));reaction=float(res[fixed].sum());balance=adv-heat-end_f-end_s-reaction
    # Raw direct flux on both sides, independently of residual recovery.
    grad=np.vstack((np.einsum('ei,eia->ea',theta[Ef],gf),np.einsum('ei,eia->ea',theta[Es],gs)));kcell=np.where(region==0,kf,ks)
    def outward(ix):
        xx=X[F[ix]];av=np.cross(xx[:,1]-xx[:,0],xx[:,2]-xx[:,0])/2;av*=np.where(np.einsum('ij,ij->i',av,X[opp[ix]]-xx[:,0])>0,-1.,1.)[:,None];return float(np.sum(-kcell[owner[ix]]*np.einsum('ij,ij->i',grad[owner[ix]],av)))
    fi=np.where(region[owner[inter]]==0,inter,inter+1);si=np.where(region[owner[inter]]==1,inter,inter+1);raw_f=-outward(fi);raw_s=outward(si)
    # Recover local flux at each interior interface plane by summing the fluid regional residual.
    # Face area is lumped consistently to shared interface nodes. End-plane flux is ambiguous.
    wa,_=facegeom(Xf,W);lump=np.bincount(W.ravel(),weights=np.repeat(wa/3,3),minlength=n)
    section_ids=m['section_nodes'];areas=lump[section_ids].sum(1)
    qplane=(rf[section_ids]*(lump[section_ids]>0)).sum(1)/areas;qplane[[0,-1]]=np.nan
    perimeter=wa.sum()/L;qpoly=heat/(perimeter*L);sel=(s>=.6*L)&(s<=.8*L)
    delta=Tw-Tb;Nu=np.divide(qplane*D,kf*delta,out=np.full_like(delta,np.nan),where=abs(delta)>1e-14)
    Nu_gen=np.divide(qpoly*D,kf*delta,out=np.full_like(delta,np.nan),where=abs(delta)>1e-14)
    nu_dev=float(np.mean(Nu[sel]));bulk_slope=float(np.polyfit(s[sel],Tb[sel],1)[0]);
    d=dict(test=label,mode=mode,level=level,fluid_tets=ne,solid_tets=len(Es),nodes=n,interface_faces=len(inter),interface_nodes=len(ii),shared_interface_temperature_jump_K=0.,Re=Ub*D/nu,fluid_conductivity_W_mK=kf,solid_conductivity_W_mK=ks,heat_generated_W=heat,analytic_circular_heat_W=float(np.pi*(Ro*Ro-R*R)*L*qv),outlet_advective_gain_W=adv,inlet_combined_reaction_W=reaction,outlet_prescribed_inward_heat_W=end_f+end_s,global_energy_error_pct=float(100*balance/heat),direct_global_energy_error_pct=float(100*(adv+outward(ext)-heat)/heat),interface_fluid_inward_reaction_free_W=transfer,interface_solid_outward_reaction_free_W=solid_out,interface_balance_pct=float(100*(transfer-solid_out)/heat),interface_fixed_inlet_nodes=len(fixed_i),interface_fixed_combined_reaction_W=float(res[fixed_i].sum()),interface_direct_fluid_inward_W=raw_f,interface_direct_solid_outward_W=raw_s,fluid_region_balance_pct=float(100*(adv-end_f-rf[fixed].sum()-transfer)/heat),solid_region_balance_pct=float(100*(solid_out-heat-end_s-rs[fixed].sum())/heat),bulk_out_K=float(Tin+Tb[-1]),T_min_K=float(Tin+theta.min()),T_max_K=float(Tin+theta.max()),Nu_reaction_30_40D=nu_dev,Nu_using_generated_heat_30_40D=float(np.mean(Nu_gen[sel])),mean_interface_heat_flux_30_40D_W_m2=float(np.mean(qplane[sel])),generated_heat_per_interface_area_W_m2=float(qpoly),Nu_reference=Nu_ref,Nu_error_pct=float(100*(nu_dev/Nu_ref-1)),bulk_slope_K_m=bulk_slope,bulk_slope_polygon_using_inlet_Q_K_m=float(heat/(L*rhocp*Q[0])),section_flux_error_pct=float(100*np.max(abs(Q/Q[0]-1))),linear_residual=rel,assembly_s=assembly,solve_s=solve)
    if mode=='developed_exact':
        for name,ee,vv in [('fluid',Ef,Vf),('solid',Es,Vs)]:
            xq=np.einsum('qi,eia->eqa',NQ,X[ee]);tq=theta[ee]@NQ.T;d[name+'_L2_RMS_K']=float(np.sqrt(np.sum(vv[:,None]*(tq-exact(xq))**2)/(4*vv.sum())))
    d['pass']=bool(np.isfinite(theta).all() and rel<1e-8 and abs(d['global_energy_error_pct'])<1e-6 and abs(d['interface_balance_pct'])<1e-6 and abs(d['Nu_error_pct'])<c.get('Nu_accept_pct',10) and abs(d['fluid_region_balance_pct'])<1e-6 and abs(d['solid_region_balance_pct'])<1e-6)
    if mode=='developed_exact':d['pass'] &= max(d['fluid_L2_RMS_K'],d['solid_L2_RMS_K'])<(c.get('analytic_fine_rms_accept_K',.1) if level==max(c['analytic_levels']) else c.get('analytic_coarse_rms_accept_K',.3))
    folder=out/label;folder.mkdir();np.savetxt(folder/'sections.csv',np.c_[s/D,Q,Tin+Tb,Tin+Tw,qplane,Nu,Nu_gen],delimiter=',',header='x_D,Q,Tb_K,Ti_K,q_interface_reaction_W_m2,Nu_reaction,Nu_generated_heat',comments='')
    np.savez_compressed(folder/'checkpoint.npz',X=X,E=E,T=theta+Tin,material_id=region,fluid_u=u,interface_faces=F[inter]);
    if c.get('save_vtu',True):write_vtu(folder/'temperature.vtu',X,E,theta+Tin,region,np.array([kf,ks]),np.array([0.,qv]))
    d['seconds']=time.perf_counter()-start;(folder/'result.json').write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True);return d

def run(c):
    out=P(c['output']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);(out/'case.json').write_text(json.dumps(c,indent=2));print('OUTPUT',out,flush=True);rows=[]
    for lev in c['analytic_levels']:
        path=out/f'fluid_L{lev}.npz';generate(path,3*lev,40*lev,c['diameter'],c['length_d']);m=dict(np.load(path));X=m['X'];u=np.zeros_like(X);R=c['diameter']/2;u[:,2]=2*c['bulk_velocity']*np.maximum(0,1-np.sum(X[:,:2]**2,axis=1)/R**2);u[np.unique(m['wall_faces'])]=0
        d=run_one(c,m,u,c['nu'],c['fluid_density'],'developed_exact',out,f'T6A_exact_L{lev}',lev)
        if rows:
            for k in ('fluid','solid'):d[k+'_L2_order']=float(np.log(rows[-1][k+'_L2_RMS_K']/d[k+'_L2_RMS_K'])/np.log(lev/rows[-1]['level']))
            d['pass'] &= min(d['fluid_L2_order'],d['solid_L2_order'])>=c.get('analytic_min_order',1.7)
        rows.append(d)
        (out/'result.json').write_text(json.dumps(dict(all_pass=all(x['pass'] for x in rows),complete=False,tests=rows),indent=2))
    if c.get('run_physical',True):
        flow=P(c['flow_run']);fc=json.loads((flow/'case.json').read_text());fr=json.loads((flow/'result.json').read_text());m=dict(np.load(fc['mesh']));cp=dict(np.load(flow/'checkpoint.npz'))
        if not fr.get('converged') or fr.get('diverged') or np.max(abs(cp['nut']))>1e-15:raise ValueError('Choose a converged laminar checkpoint')
        if not np.array_equal(m['X'],cp['X']) or not np.array_equal(np.sort(m['E'],axis=1),np.sort(cp['E'],axis=1)):raise ValueError('flow mesh mismatch')
        c2=dict(c,bulk_velocity=fr['bulk_velocity']);d=run_one(c2,m,cp['u'],fc['nu'],fc.get('density',1.),'physical',out,'T6B_frozen_flow',2);d['flow_run']=str(flow);rows.append(d)
    result=dict(all_pass=all(x['pass'] for x in rows),complete=True,tests=rows);(out/'result.json').write_text(json.dumps(result,indent=2));print('T6', 'PASS' if result['all_pass'] else 'FAIL');return 0 if result['all_pass'] else 2
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();raise SystemExit(run(json.loads(P(a.case).read_text())))
