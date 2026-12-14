#!/usr/bin/env python3
"""Patchwise normal reaction and applied shear; algebraic constant-test audit."""
import json,sys
from pathlib import Path
import numpy as np
from a1_reaction import topology,geometry,evaluate,rule,LOCAL
from a3_boundary import facekeys

def advective_volume(X,E,U,cm):
    # Integral of (u.grad)u. Same 27-point wall / four-point affine interior
    # rules as the production dynamic assembly. Affine bulk integrates exactly.
    result=np.zeros(3)
    for i in range(0,len(E),1024):
        e=E[i:i+1024];xx=X[e];uu=U[e];mask=cm[i:i+len(e)];vol,g,_,n,*_=geometry(xx);gu=np.einsum('eia,eib->eab',uu,g);bulk=~mask.any(1)
        result+=np.sum(vol[bulk,None]*np.einsum('eab,eb->ea',gu[bulk],uu[bulk].mean(1)),axis=0)
        if bulk.all():continue
        xx=xx[~bulk];uu=uu[~bulk];mask=mask[~bulk];vol=vol[~bulk];g=g[~bulk];n=n[~bulk];gu=gu[~bulk];amp=-20/27*np.einsum('efja,efa->ef',uu[:,LOCAL],n)*mask
        for N,w in rule(3):
            u=np.einsum('i,eia->ea',N,uu);grad=gu.copy()
            for f,(a,b,c) in enumerate(LOCAL):
                v=27*N[a]*N[b]*N[c];dg=27*(N[b]*N[c]*g[:,a]+N[a]*N[c]*g[:,b]+N[a]*N[b]*g[:,c]);vamp=amp[:,f,None]*n[:,f];u+=v*vamp;grad+=vamp[:,:,None]*dg[:,None,:]
            result+=w*np.sum(vol[:,None]*np.einsum('eab,eb->ea',grad,u),axis=0)
    return result

def post(run):
    run=Path(run);c=json.loads((run/'case.json').read_text());m=np.load(c['mesh']);cp=np.load(run/'checkpoint.npz');X,E,U,P,nut=[cp[k] for k in ('X','E','u','p','nut')];wf=m['wall_faces'];owners,inv,opp,mask=topology(E,wf);out={};rho=c.get('density',1.);nu=c['nu']
    for i in range(0,len(owners),512):
        e=E[owners[i:i+512]];d=evaluate(X[e],U[e],P[e],nut[e],mask[i:i+512],nu,c['graddiv'],c['supg']);sel=np.flatnonzero((inv>=i)&(inv<i+len(e)));j=inv[sel]-i
        for k,v in d.items():
            if k not in out:out[k]=np.empty((len(wf),)+v.shape[2:])
            out[k][sel]=v[j,opp[sel]]
    keys=[tuple(f) for f in np.sort(wf,axis=1)];physset=facekeys(m['traction_faces']);phys=np.array([k in physset for k in keys]);out['shear'][~phys]=0.;out['yplus'][~phys]=0.
    area=out['area'];normal=out['normal'];F=lambda v,sel:rho*np.sum(area[sel,None]*v[sel],axis=0);react=out['reaction'][:,None]*normal;direct=out['direct'][:,None]*normal;allw=np.ones(len(wf),bool);wall=F(react+out['shear'],allw)
    res={'iteration':int(cp['it']),'turbulence_model':c['turbulence_model'],'patches':{},'max_integrated_face_mean_abs':float(np.max(abs(out['net']))),'all_wall_reaction_plus_shear_N':wall.tolist()}
    for name in sorted(k[6:] for k in m.keys() if k.startswith('patch_')):
        p=facekeys(m['patch_'+name]);s=np.array([k in p for k in keys]);res['patches'][name]={'normal_reaction_N':F(react,s).tolist(),'normal_direct_N':F(direct,s).tolist(),'applied_shear_N':F(out['shear'],s).tolist(),'max_mean_normal_velocity':float(np.max(abs(out['net'][s]))),'abs_leakage_m3_s':float(np.dot(area[s],out['leak'][s]))}
    cm=np.zeros((len(E),4),bool);cm[owners]=mask;adv=rho*advective_volume(X,E,U,cm);res['volume_advective_N']=adv.tolist()
    rows=json.loads((run/'history.json').read_text());row=next((r for r in reversed(rows) if 'a3_inlet_residual_N' in r),None)
    if row is not None:
        # History indices restart locally; source iteration recovered from result if available.
        try:source=int(json.loads((run/'result.json').read_text()).get('source_iteration',0))
        except (OSError,ValueError):source=0
        res['native_diagnostic_iteration']=int(row['it'])+source
        res['native_patch_states']=row['a3_patches'];res['native_slip_state_max']=row['a3_slip_state_max'];res['tau_fixed_nodes']=row['a3_tau_fixed_nodes'];res['tau_free_nodes']=row['a3_tau_free_nodes'];res['slip_only_free_tau_nodes']=row['a3_slip_only_nodes']
        if res['native_diagnostic_iteration']==res['iteration']:
            inlet=np.array(row['a3_inlet_residual_N']);free=np.array(row['a3_free_residual_sum_N']);total=np.array(row['a3_all_residual_sum_N']);res.update(inlet_algebraic_reaction_on_fluid_N=inlet.tolist(),free_momentum_residual_sum_N=free.tolist(),all_momentum_residual_sum_N=total.tolist(),wall_minus_inlet_plus_advection_N=(wall-inlet+adv).tolist(),constant_test_identity_defect_N=(wall+adv-total).tolist(),constant_test_identity_relative=float(np.linalg.norm(wall+adv-total)/max(np.linalg.norm(wall),1e-30)),free_residual_relative_to_wall=float(np.linalg.norm(free)/max(np.linalg.norm(wall),1e-30)))
        else:res['balance_note']='Native diagnostic is not at saved checkpoint; algebraic balance skipped.'
    (run/'a3_forces.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2));return res
if __name__=='__main__':post(sys.argv[1])
