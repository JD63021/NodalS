#!/usr/bin/env python3
"""Ahmed force recovery: x drag, z lift, y lateral; kinematic pressure."""
from pathlib import Path
import json,sys
import numpy as np
from a5_reaction import topology,geometry,evaluate,LOCAL,face_rule
from a3_boundary import facekeys
from a3_forces import advective_volume

class WallForces:
    def __init__(self,m,X,E):
        self.X=X;self.E=E;self.wf=m['wall_faces'];self.owners,self.inv,self.opp,self.mask=topology(E,self.wf)
        keys=[tuple(f) for f in np.sort(self.wf,axis=1)];phys=facekeys(m['traction_faces']);body=facekeys(m['body_faces']);self.phys=np.array([k in phys for k in keys]);self.body=np.array([k in body for k in keys]);assert self.body.any() and np.all(self.phys[self.body])
        self.patches={}
        for name in sorted(k[6:] for k in m.keys() if k.startswith('patch_')):
            p=facekeys(m['patch_'+name]);self.patches[name]=np.array([k in p for k in keys]);assert self.patches[name].any()
        self.qarea=float(m['reference_area']);self.speed=float(m['reference_speed']);self.angle=int(m['slant_deg'])
    def evaluate(self,c,U,P,nut,full=False,states=None):
        selected=np.flatnonzero(np.ones(len(self.wf),bool) if full else self.body);owners=np.unique(self.inv[selected]);out={}
        for start in range(0,len(owners),512):
            ids=owners[start:start+512];e=self.E[self.owners[ids]];d=evaluate(self.X[e],U[e],P[e],nut[e],self.mask[ids],c['nu'],c['graddiv'],c['supg']);s=np.flatnonzero(np.isin(self.inv[selected],ids));j=np.searchsorted(ids,self.inv[selected[s]])
            for k,v in d.items():
                if k not in out:out[k]=np.empty((len(selected),)+v.shape[2:])
                out[k][s]=v[j,self.opp[selected[s]]]
        if states is None or states.shape!=(len(self.wf),8):raise ValueError('Adaptive wall states required; centroid traction is not valid here')
        out['shear']=states[selected,5,None]*states[selected,:3];out['yplus']=states[selected,6].copy()
        out['shear'][~self.phys[selected]]=0.;out['yplus'][~self.phys[selected]]=0.
        rho=c.get('density',1.);q=.5*rho*self.speed**2*self.qarea;a=out['area'];n=out['normal'];b=self.body[selected]
        F=lambda v,s:rho*np.sum(a[s,None]*v[s],axis=0)
        norm=lambda k,s:F(out[k][:,None]*n,s)
        tang=F(out['shear'],b);react=norm('reaction',b);direct=norm('direct',b);gal=norm('reaction_no_stab',b);stab=norm('stabilization',b)
        fr=react+tang;fd=direct+tang;fg=gal+tang;refD,refL=(.299,.345) if self.angle==25 else (.279,.004)
        result=dict(cd_reaction=float(fr[0]/q),cl_reaction=float(fr[2]/q),cy_reaction=float(fr[1]/q),cd_direct=float(fd[0]/q),cl_direct=float(fd[2]/q),cy_direct=float(fd[1]/q),cd_galerkin=float(fg[0]/q),cl_galerkin=float(fg[2]/q),cd_normal=float(react[0]/q),cl_normal=float(react[2]/q),cd_tangential=float(tang[0]/q),cl_tangential=float(tang[2]/q),cd_stabilization=float(stab[0]/q),cl_stabilization=float(stab[2]/q),reference_cd=refD,reference_cl=refL,drag_error_pct=float(100*(fr[0]/q/refD-1)),lift_absolute_error=float(fr[2]/q-refL),body_reaction_N=fr.tolist(),body_direct_N=fd.tolist(),body_normal_reaction_N=react.tolist(),body_applied_shear_N=tang.tolist(),body_yplus_mean=float(np.average(out['yplus'][b],weights=a[b])),body_yplus_quantiles=np.quantile(out['yplus'][b],[0,.1,.5,.9,1]).tolist(),body_normal_traction_difference_rms_Pa=float(rho*np.sqrt(np.average((out['reaction'][b]-out['direct'][b])**2,weights=a[b]))),body_net_wall_flux_m3_s=float(np.dot(a[b],out['net'][b])),body_abs_wall_flux_m3_s=float(np.dot(a[b],out['leak'][b])))
        result.update(drag_direct_error_pct=float(100*(fd[0]/q/refD-1)),lift_direct_error_pct=float(100*(fd[2]/q/refL-1)),drag_reaction_error_pct=float(100*(fr[0]/q/refD-1)))
        for term in ('graddiv','supg'):
            f=norm('stabilization_'+term,b)
            result['cd_'+term]=float(f[0]/q);result['cl_'+term]=float(f[2]/q)
        result['cd_stab_split_defect']=result['cd_stabilization']-result['cd_graddiv']-result['cd_supg']
        result['cl_stab_split_defect']=result['cl_stabilization']-result['cl_graddiv']-result['cl_supg']
        if not full:return result
        allw=np.ones(len(selected),bool);wall=norm('reaction',allw)+F(out['shear'],allw);walld=norm('direct',allw)+F(out['shear'],allw);result.update(all_wall_reaction_N=wall.tolist(),all_wall_direct_N=walld.tolist(),max_integrated_face_mean_abs=float(np.max(abs(out['net']))),all_wall_net_flux_m3_s=float(np.dot(a,out['net'])),all_wall_abs_flux_m3_s=float(np.dot(a,out['leak'])),all_wall_convective_momentum_N=F(out['conv'],allw).tolist(),patches={})
        for name,sel in self.patches.items():
            r=norm('reaction',sel);d=norm('direct',sel);t=F(out['shear'],sel);st=norm('stabilization',sel);result['patches'][name]=dict(reaction_plus_shear_N=(r+t).tolist(),direct_plus_shear_N=(d+t).tolist(),normal_reaction_N=r.tolist(),applied_shear_N=t.tolist(),stabilization_N=st.tolist(),cd=float((r+t)[0]/q),cl=float((r+t)[2]/q),cy=float((r+t)[1]/q),area_m2=float(a[sel].sum()),abs_leakage_m3_s=float(np.dot(a[sel],out['leak'][sel])))
        for name,sel in self.patches.items():
            for term in ('graddiv','supg'):
                f=norm('stabilization_'+term,sel);result['patches'][name][term+'_reaction_N']=f.tolist();result['patches'][name]['cd_'+term]=float(f[0]/q);result['patches'][name]['cl_'+term]=float(f[2]/q)
        return result,out

def open_stress(c,m,X,E,U,P,nut,mask):
    rho=c.get('density',1.);force=np.zeros(3);flux={};details={}
    for name in ('inlet','outlet'):
        faces=m[name+'_faces'];owners,iv,op,_=topology(E,faces);f=np.zeros(3);Q=0.
        for start in range(0,len(faces),512):
            s=slice(start,start+512);ids=owners[iv[s]];e=E[ids];xx=X[e];uu=U[e];pp=P[e];nt=nut[e];mm=mask[ids];_,g,_,nn,aa,_=geometry(xx);o=op[s];j=np.arange(len(e));n=nn[j,o];a=aa[j,o];fl=LOCAL[o];gu0=np.einsum('eia,eib->eab',uu,g);amp=-20/27*np.einsum('efja,efa->ef',uu[:,LOCAL],nn)*mm
            for bary,w in face_rule():
                N=np.zeros((len(e),4));N[j[:,None],fl]=bary;u=np.einsum('ei,eia->ea',N,uu);gu=gu0.copy()
                for h,(i,k,l) in enumerate(LOCAL):
                    v=27*N[:,i]*N[:,k]*N[:,l];dg=27*(N[:,k,None]*N[:,l,None]*g[:,i]+N[:,i,None]*N[:,l,None]*g[:,k]+N[:,i,None]*N[:,k,None]*g[:,l]);vamp=amp[:,h,None]*nn[:,h];u+=v[:,None]*vamp;gu+=vamp[:,:,None]*dg[:,None,:]
                div=np.trace(gu,axis1=1,axis2=2);nu=c['nu']+np.einsum('ei,ei->e',N,nt);p=np.einsum('ei,ei->e',N,pp);S=nu[:,None,None]*(gu+gu.transpose(0,2,1)-2/3*div[:,None,None]*np.eye(3))-p[:,None,None]*np.eye(3);f+=w*np.sum(a[:,None]*np.einsum('eab,eb->ea',S,n),axis=0);Q+=w*np.dot(a,np.einsum('ea,ea->e',u,n))
        force+=rho*f;flux[name]=float(Q);details[name]=(rho*f).tolist()
    return force,flux,details

def post(run):
    run=Path(run);c=json.loads((run/'case.json').read_text());m=np.load(c['mesh']);cp=np.load(run/'checkpoint.npz');X,E,U,P,nut=[cp[k] for k in ('X','E','u','p','nut')];assert np.array_equal(X,m['X']) and np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1));w=WallForces(m,X,E);r,d=w.evaluate(c,U,P,nut,True,states=cp['adaptive_wall_states']);r['iteration']=int(cp['it']);r['tets']=len(E);r['nodes']=len(X);rho=c.get('density',1.);cm=np.zeros((len(E),4),bool);cm[w.owners]=w.mask;adv=rho*advective_volume(X,E,U,cm);stress,flux,details=open_stress(c,m,X,E,U,P,nut,cm);wall=np.array(r['all_wall_reaction_N']);direct=np.array(r['all_wall_direct_N']);expected=stress-adv;defect=wall-expected;drag=abs(r['body_reaction_N'][0]);r.update(volume_advective_N=adv.tolist(),open_stress_N=stress.tolist(),open_boundary_stresses_N=details,physical_expected_wall_N=expected.tolist(),physical_balance_defect_N=defect.tolist(),physical_direct_defect_N=(direct-expected).tolist(),physical_axial_balance_pct_body_drag=float(100*defect[0]/max(drag,1e-30)),physical_axial_balance_pct_expected_wall=float(100*defect[0]/max(abs(expected[0]),1e-30)),mass_flux_error_pct=100*(flux['outlet']/(-flux['inlet'])-1),wall_abs_leakage_pct_inlet=100*r['all_wall_abs_flux_m3_s']/(-flux['inlet']))
    rows=json.loads((run/'history.json').read_text());result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else {};source=int(result.get('source_iteration',0))
    row=next((row for row in reversed(rows) if row.get('it',-1)+source==r['iteration'] and 'a3_inlet_residual_N' in row),None)
    if row is not None:
        inlet=np.asarray(row['a3_inlet_residual_N']);free=np.asarray(row['a3_free_residual_sum_N']);total=np.asarray(row['a3_all_residual_sum_N']);r.update(inlet_algebraic_reaction_N=inlet.tolist(),free_momentum_residual_sum_N=free.tolist(),discrete_balance_defect_N=(wall+adv-inlet).tolist(),constant_test_identity_defect_N=(wall+adv-total).tolist(),constant_test_identity_relative=float(np.linalg.norm(wall+adv-total)/max(np.linalg.norm(wall),1e-30)),native_slip_state_max=row.get('a3_slip_state_max'),native_patch_states=row.get('a3_patches'),slip_only_free_tau_nodes=row.get('a3_slip_only_nodes'))
    else:r['balance_note']='No matching native diagnostic at this saved checkpoint; algebraic audit skipped.'
    sd=cp['adaptive_sampling'];r['adaptive_sampling_checkpoint']={}
    for name,sel in w.patches.items():
        sel=sel&w.phys
        if not sel.any():continue
        a=d['area'][sel];v=sd[sel];r['adaptive_sampling_checkpoint'][name]={ 'spalding_modes':{str(i):int(np.count_nonzero(v[:,0]==i)) for i in range(4)},'tau_modes':{str(i):int(np.count_nonzero(v[:,1]==i)) for i in range(4)},'spalding_low_yplus':np.quantile(v[:,5],[0,.25,.5,.75,1]).tolist(),'spalding_high_yplus':np.quantile(v[:,6],[0,.25,.5,.75,1]).tolist(),'tau_yplus':np.quantile(v[:,7],[0,.25,.5,.75,1]).tolist(),'centroid_yplus':np.quantile(v[:,8],[0,.25,.5,.75,1]).tolist(),'spalding_high_mean':float(np.average(v[:,6],weights=a)),'tau_mean':float(np.average(v[:,7],weights=a))}
    np.savetxt(run/'a4_adaptive_samples.csv',np.column_stack([X[w.wf].mean(1),w.phys,w.body,sd]),delimiter=',',header='x,y,z,physical,body,spalding_mode,tau_mode,spalding_y_low_m,spalding_y_high_m,tau_y_m,spalding_yplus_low,spalding_yplus_high,tau_yplus,centroid_yplus',comments='')
    (run/'a4_adaptive_forces.json').write_text(json.dumps(r,indent=2)+'\n');np.savetxt(run/'a4_adaptive_wall.csv',np.column_stack([X[w.wf].mean(1),w.body,d['normal'],d['area'],d['pressure'],d['reaction'],d['direct'],d['stabilization'],d['shear'],d['yplus']]),delimiter=',',header='x,y,z,is_body,nx,ny,nz,area,p_kin,normal_reaction_kin,normal_direct_kin,normal_stab_kin,shear_x_kin,shear_y_kin,shear_z_kin,yplus',comments='');print(json.dumps(r,indent=2));print('it  CD reaction   CD direct     CL reaction   CL direct    mom rel    cont rel')
    for row in rows:
        if 'cd_reaction' in row:print(f'{row["it"]+source:5d} {row["cd_reaction"]:12.7f} {row["cd_direct"]:12.7f} {row["cl_reaction"]:12.7f} {row["cl_direct"]:12.7f} {row.get("nonlinear_mom",float("nan")):10.3e} {row.get("nonlinear_cont",float("nan")):10.3e}')
    return r
if __name__=='__main__':post(sys.argv[1])
