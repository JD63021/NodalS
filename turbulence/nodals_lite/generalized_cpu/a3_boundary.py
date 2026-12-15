"""Independent face policies and native wall state audit."""
import numpy as np
from a1_reaction import rule

def facekeys(f):return {tuple(x) for x in np.sort(np.asarray(f,dtype=int),axis=1)}
def configure(m,wf,we,wo,mask,bf):
    if not bf:raise ValueError('A3 requires BF3')
    keys=[tuple(x) for x in np.sort(wf,axis=1)];allkeys=set(keys)
    physkeys=facekeys(m['traction_faces']) if 'traction_faces' in m else allkeys
    turbkeys=facekeys(m['turbulence_wall_faces']) if 'turbulence_wall_faces' in m else physkeys
    if not turbkeys or not turbkeys<=physkeys<=allkeys:raise ValueError('Require nonempty SST wall subset of physical traction subset of impermeable walls')
    phys=np.array([k in physkeys for k in keys]);turb=np.array([k in turbkeys for k in keys]);mask=mask.copy()
    np.bitwise_or.at(mask,we[~phys],1<<(wo[~phys]+4))
    assert np.all(((mask>>4)&15)&~(mask&15)==0)
    names=[];ids=np.full(len(wf),-1,int)
    for name in sorted(k[6:] for k in m.keys() if k.startswith('patch_')):
        p=facekeys(m['patch_'+name]);sel=np.array([k in p for k in keys]);
        if not p<=allkeys or np.any(ids[sel]>=0):raise ValueError('Invalid/overlapping patch '+name)
        ids[sel]=len(names);names.append(name)
    if not names: names=['physical','slip'];ids=np.where(phys,0,1)
    if np.any(ids<0):raise ValueError('Patch coverage incomplete')
    print('A3_BOUNDARY',dict(impermeable=len(wf),traction=int(phys.sum()),sst_wall=int(turb.sum()),slip=int((~phys).sum()),patches={name:int((ids==i).sum()) for i,name in enumerate(names)}),flush=True)
    return phys,turb,ids,names,mask

def state_audit(w,phys,wa,wn,mean,ids,names):
    if not np.isfinite(w).all():raise RuntimeError('Nonfinite native wall state')
    s=~phys
    slip=float(np.max(abs(w[s,4:8]))) if s.any() else 0.
    if slip!=0:raise RuntimeError('A3 slip states not zero: stale/unpatched library? '+str(slip))
    if np.any(w[phys,5]<=0):raise RuntimeError('Physical wall beta must be positive')
    err=float(np.max(abs(mean)))
    if err>1e-10*max(1.,float(np.max(abs(w[:,3])))):raise RuntimeError('Integrated BF3 mean defect '+str(err))
    shear=w[:,5,None]*w[:,:3];d={'a3_slip_state_max':slip,'a3_face_mean_max':err,'a3_physical_beta_min':float(w[phys,5].min()),'a3_patches':{}}
    for i,name in enumerate(names):
        sel=ids==i;d['a3_patches'][name]={'faces':int(sel.sum()),'area':float(wa[sel].sum()),'native_shear_kinematic_integral':np.sum(wa[sel,None]*shear[sel],axis=0).tolist(),'max_beta':float(w[sel,5].max()) if sel.any() else 0.0}
    return d

def audit_distance(X,E,mask,dist,off,optimized,H):
    light=bool(optimized) and optimized!='full';lightN=np.full((4,4),.1381966011250105);np.fill_diagonal(lightN,.5854101966249685);fullN=np.array([N for N,_ in rule(3)])
    err=0.;pos=0
    for i,e in enumerate(E):
        N=lightN if light and not mask[i] else fullN;y=N@X[e,1];ref=np.minimum(y,H-y)
        start=int(off[i]) if off is not None else 27*i
        err=max(err,float(np.max(abs(dist.reshape(-1)[start:start+len(N)]-ref))))
    if err>1e-10*max(H,1.):raise RuntimeError('A3 SST distance includes slip or is wrong: '+str(err))
    print('A3_WALL_DISTANCE PASS max_abs_error=',err,flush=True)
