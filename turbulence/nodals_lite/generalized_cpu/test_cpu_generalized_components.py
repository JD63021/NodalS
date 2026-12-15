import numpy as np
from itertools import permutations
from named_mesh import build_mesh, exterior
from laminar_boundary import prepare_laminar, laminar_wall_forces
N=4
X=np.array(list(np.ndindex(N+1,N+1,N+1)),float)
I=np.arange(len(X)).reshape((N+1,)*3);E=[]
for a in np.ndindex(N,N,N):
    for order in permutations(range(3)):
        p=np.array(a);tet=[I[tuple(p)]]
        for j in order:p=p.copy();p[j]+=1;tet.append(I[tuple(p)])
        E.append(tet)
E=np.array(E);F,_=exterior(E);v=X[F];cent=v.mean(1)
patches={};used=np.zeros(len(F),bool)
for name,axis,pos in [('in_a',0,0),('in_b',1,0),('out_a',0,N),('out_b',1,N)]:
    other=1-axis
    sel=np.all(v[:,:,axis]==pos,axis=1)&(cent[:,other]>1)&(cent[:,other]<3)&(cent[:,2]>1)&(cent[:,2]<3)
    assert not np.any(sel&used);patches[name]=F[sel];used|=sel
sel=np.all(v[:,:,2]==0,axis=1)&~used;patches['bottom']=F[sel];used|=sel;patches['wall']=F[~used]
cfg=dict(flow_model='laminar',nu=.01,density=2.,boundaries={'in_a':{'type':'velocity_inlet','velocity':[2,0,0]},'in_b':{'type':'velocity_inlet','velocity':[0,3,0]},'out_a':{'type':'pressure_outlet','pressure_Pa':10},'out_b':{'type':'pressure_outlet','pressure_Pa':-20},'bottom':{'type':'no_slip'},'wall':{'type':'no_slip'}})
m=build_mesh(X,E,patches,cfg,.001);g=prepare_laminar(cfg,m);port=g['ports'];U=g['bc'];rho=cfg['density'];X,E=g['X'],g['E']
assert np.all(U[g['wall']]==0)
q=port.diagnostics(U,np.zeros(len(X)),rho);assert q['in_a']['flow_m3_s']<0 and q['in_b']['flow_m3_s']<0
load=port.pressure_rhs(rho).reshape(3,len(X)).T
assert np.allclose(load.sum(0),[-20e-6,40e-6,0],atol=1e-15)
# Constant pressure shift: G p = -int p div(v), on free velocity rows;
# all no-slip/inlet nodes eliminated, so only the outlet boundary contributes.
p0=7.;base=port.pressure_rhs(rho)
for k in port.outlets:cfg['boundaries'][k]['pressure_Pa']+=p0*rho
shift=port.pressure_rhs(rho)-base
J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);V=np.linalg.det(J)/6
weak=np.zeros_like(X)
np.add.at(weak,E.ravel(),(-p0*V[:,None,None]*g['grad']).reshape(-1,3))
assert np.allclose(shift[g['uf']],weak.T.ravel()[g['uf']],atol=1e-16)
r=laminar_wall_forces(cfg,g,np.zeros_like(U),np.full(len(X),3.))
assert np.allclose(r['bottom']['direct_plus_shear_N'],[0,0,-96e-6],atol=1e-15)
assert r['bottom']['mean_wall_shear_Pa']==0
print('PASS: two unequal pressure outlet loads, pressure-shift weak form on free P1 DOFs, no-slip rim, two independent laminar inlets and direct wall force')
