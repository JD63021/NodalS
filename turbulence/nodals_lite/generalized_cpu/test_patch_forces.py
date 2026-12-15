import numpy as np
from patch_forces import PatchForces
X=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
E=np.array([[0,1,2,3]])
wf=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
ids=np.arange(4); names=['z','y','x','diagonal']
cfg=dict(nu=.01,graddiv=1.,supg=1.,density=2.,boundaries={n:{} for n in names})
state=np.zeros((4,8));diag=np.zeros((4,9));diag[:,8]=[11.,22.,33.,44.]
f=PatchForces(X,E,wf,ids,names,cfg)
r=f.evaluate(cfg,np.zeros_like(X),np.full(4,3.),np.zeros(4),state,diag)
expected=np.array([[0,0,-3],[0,-3,0],[-3,0,0],[3,3,3]])
assert np.allclose([r[n]['reaction_plus_shear_N'] for n in names],expected,atol=1e-12)
assert np.allclose([r[n]['direct_plus_shear_N'] for n in names],expected,atol=1e-12)
assert np.allclose(np.sum([r[n]['reaction_plus_shear_N'] for n in names],axis=0),0,atol=1e-12)
state[0,:3]=[2,0,0];state[0,5]=.5
r=f.evaluate(cfg,np.zeros_like(X),np.full(4,3.),np.zeros(4),state,diag)
assert np.allclose(r['z']['reaction_plus_shear_N'],[1,0,-3])
assert r['z']['mean_wall_shear_Pa']==2 and r['z']['centroid_yplus_mean']==11
cfg['boundaries']['y']['monitor_traction']=False
r=PatchForces(X,E,wf,ids,names,cfg).evaluate(cfg,np.zeros_like(X),np.full(4,3.),np.zeros(4),state,diag)
assert 'y' not in r
print('PASS: pressure force direction, density conversion, closed surface balance, applied shear addition, selected-patch monitoring')
