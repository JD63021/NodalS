from itertools import permutations
import numpy as np
from named_mesh import build_mesh,exterior
from generalized_patches import Ports
N=4
X=np.array(list(np.ndindex(N+1,N+1,N+1)),dtype=float)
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
cfg={'boundaries':{'in_a':{'type':'velocity_inlet','velocity':[2,0,0],'k':.1,'omega':10},'in_b':{'type':'velocity_inlet','velocity':[0,3,0],'k':.2,'omega':20},'out_a':{'type':'pressure_outlet'},'out_b':{'type':'pressure_outlet'},'bottom':{'type':'slip'},'wall':{'type':'wall_function'}}}
d=build_mesh(X,E,patches,cfg,.001)
F,owner=exterior(d['E']);tags=np.full(len(F),-1,dtype=int);index={tuple(f):i for i,f in enumerate(F)}
for j,name in enumerate(('wall_faces','inlet_faces','outlet_faces')):tags[[index[tuple(f)] for f in d[name]]]=j
p=Ports(cfg,d,d['X'],d['E'],F,owner,tags)
v,k,t=p.inlet_values(d['initial_velocity'],.3,.3)
a,b=[np.unique(d['inlet_patch_'+x]) for x in ('in_a','in_b')]
assert not np.intersect1d(a,b).size
assert np.all(v[a]==[2,0,0]) and np.all(v[b]==[0,3,0]);assert np.all(k[a]==.1) and np.all(k[b]==.2);assert np.all(t[a]==.1) and np.all(t[b]==.05)
q=p.diagnostics(v,np.zeros(len(v)),1.)
assert np.isclose(q['in_a']['flow_m3_s'],-8e-6) and np.isclose(q['in_b']['flow_m3_s'],-12e-6)
assert len(q)==4 and len(d['traction_faces'])<len(d['wall_faces'])
assert np.all(np.linalg.det((d['X'][d['E'][:,1:]]-d['X'][d['E'][:,:1]]).transpose(0,2,1))>0)
print('PASS: connected 384-tet cube, two independent inlets, two outlets, two wall patches, slip mask, mm-to-m scale and integrated inlet flux')
