#!/usr/bin/env python3
"""Synthetic tests for sampler and native hook ABI (run by full build)."""
from pathlib import Path
import ctypes as ct
import numpy as np
from a1_reaction import geometry, LOCAL
from a4_adaptive import ptr,AdaptiveSampler
import json
root=Path(__file__).resolve().parent
class StubNative:
    class L:
        pass
# Test host sampler independently; don't use the actual GPU for synthetic geometry.
lib=ct.CDLL(str(root/'build/liba4_adaptive_sampler.so'));P=ct.c_void_p
lib.a4_adaptive_sample.argtypes=[ct.c_int]+[P]*11+[ct.c_double,P]+[ct.c_double]*4+[ct.c_int,P,P];lib.a4_adaptive_sample.restype=ct.c_int
# Two tets stacked, with common horizontal face. Start at lower z=0 wall.
# Single tetrahedron with interior ray depth 1/3 of altitude.
X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
E=np.array([[0,1,2,3]],np.int32);_,g,_,n,_,_=geometry(X[E]);g=np.ascontiguousarray(g);n=np.ascontiguousarray(n)
assert np.allclose(n[0,3],[0,0,-1])
mask=np.array([8],np.int32);adj=np.full(4,-1,np.int32);we=np.array([0,0],np.int32);wo=np.array([3,2],np.int32);phys=np.array([1,0],np.int32);U=np.tile([10.,0,0],(4,1));k=np.full(4,.1);nu=1e-5
states=np.zeros((2,8));diag=np.zeros((2,9));lag=np.array([1.,0.])
def calc(maxdist):
    code=lib.a4_adaptive_sample(2,*[ptr(a) for a in (X,E,g,n,adj,mask,we,wo,phys,U,k)],nu,ptr(lag),30.,300.,300.,maxdist,2,ptr(states),ptr(diag));assert code==0
    assert np.isfinite(states).all() and np.isfinite(diag).all()
    assert np.all(states[1]==0.) and np.all(diag[1]==0.)
    assert states[0,5]>0 and states[0,7]>0
calc(.1);assert diag[0,0]==1 and diag[0,1]==1;assert np.allclose(diag[0,2:5],[.0003,.003,.003]);assert np.isclose(states[0,6],diag[0,6]);full=states[0].copy()
calc(.002);assert diag[0,0]==2 and diag[0,1]==2;assert np.isclose(diag[0,3],.0015)
calc(.0005);assert diag[0,0]==3 and diag[0,1]==3
calc(.0001);assert diag[0,0]==0 and diag[0,1]==0;assert np.isclose(diag[0,3],.25)
lag[:]=0;calc(.1);assert diag[0,0] in (1,2,3), 'Fresh initialization did not adapt'
assert np.isclose(np.linalg.norm(full[:3])*full[5],full[4]**2)
# The same finite geometry but a target ray longer than the tetrahedron: must not sample outside.
lag[:]=.005;calc(1.);assert diag[0,0]!=1 and diag[0,1]!=1
# Two tets with shared triangular face: crossing path is valid through a connected cell.
X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,1.]])
E=np.array([[0,1,2,3],[4,2,1,3]],np.int32)
# enforce orientation
if np.linalg.det((X[E[1,1:]]-X[E[1,:1]]).T)<0:E[1,1],E[1,2]=E[1,2],E[1,1]
_,g,_,n,_,_=geometry(X[E]);g=np.ascontiguousarray(g);n=np.ascontiguousarray(n)
adj=np.full(8,-1,np.int32);adj[0]=1;adj[4]=0;mask=np.array([8,0],np.int32);U=np.tile([10.,0.,0.],(5,1));k=np.full(5,.1);lag[:]=.005
# Target=0.6; first tetra ray exits at 1/3, enters second tetra. Sample should succeed.
calc(1.);assert diag[0,0]==1 and diag[0,1]==1,diag
# The actual CUDA library is only loaded when present; check the exported upload symbol, not a simulation.
for p in (root/'build').glob('librans_a4_adaptive_*.so'):
    native=ct.CDLL(str(p));assert native.rans_a4_adaptive_set and native.rans_is_cuda()==1
print('A4_ADAPTIVE AUDIT PASS: full interval; 150 and 30 fallbacks; centroid fallback; fresh initial field; slip; boundary rejection; cross-tet trace; traction magnitude.')
