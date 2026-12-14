#!/usr/bin/env python3
import ctypes as ct,sys
from pathlib import Path
import numpy as np
import PREPARE_A7 as p
P=ct.c_void_p
ptr=lambda a:P(a.ctypes.data)
root=Path(__file__).resolve().parent
old=ct.CDLL(sys.argv[1] if len(sys.argv)>1 else str(root/'build/liba4_adaptive_sampler.so')).a4_adaptive_sample
new=ct.CDLL(sys.argv[2] if len(sys.argv)>2 else str(root/'build/liba7_adaptive_sampler.so')).a7_adaptive_sample
args=[ct.c_int]+[P]*11+[ct.c_double,P]+[ct.c_double]*4+[ct.c_int,P,P]
old.argtypes=args;new.argtypes=args+[ct.c_int,P,P,P];old.restype=new.restype=ct.c_int
# Unit tetrahedron, exact gradients and outward unit normals.
X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
E=np.array([[0,1,2,3]],np.int32);g=np.array([[[-1.,-1.,-1.],[1,0,0],[0,1,0],[0,0,1]]]);n=-g/np.linalg.norm(g,axis=2,keepdims=True)
adj=np.full(4,-1,np.int32);mask=np.array([8],np.int32);we=np.array([0,0],np.int32);wo=np.array([3,2],np.int32);phys=np.array([1,0],np.int32)
U=np.tile([10.,0,0],(4,1));k=np.full(4,.1);lag=np.array([1.,0.]);ref=np.zeros(2);ce=np.full((2,30),-2,np.int32);cb=np.zeros((2,30,4));s0=np.zeros((2,8));d0=np.zeros((2,9));s1=s0.copy();d1=d0.copy()
def run(f,s,d,maxdist,extra=()):
    code=f(2,*[ptr(a) for a in (X,E,g,n,adj,mask,we,wo,phys,U,k)],1e-5,ptr(lag),30.,300.,300.,maxdist,2,ptr(s),ptr(d),*extra);assert code==0
for md,mode in [(0.1,1),(.002,2),(.0005,3),(.0001,0)]:
    run(old,s0,d0,md);run(new,s1,d1,md,(1,ptr(ref),ptr(ce),ptr(cb)));assert np.allclose(s0,s1,rtol=1e-13,atol=1e-13) and np.allclose(d0,d1,rtol=1e-13,atol=1e-13);assert d1[0,0]==mode and np.all(s1[1]==0)
run(new,s1,d1,.1,(1,ptr(ref),ptr(ce),ptr(cb)));before=s1.copy();dist=d1[:,2:5].copy();c=ce.copy();b=cb.copy();U*=1.5;k*=2;lag[0]=2
run(new,s1,d1,.1,(0,ptr(ref),ptr(ce),ptr(cb)));assert np.array_equal(d1[:,2:5],dist) and np.array_equal(ce,c) and np.array_equal(cb,b);assert s1[0,4]>before[0,4] and s1[0,7]!=before[0,7]
# Compare unchanged geometry to the original sampler with the old reference.
lag[0]=1;run(old,s0,d0,.1);assert np.allclose(s0,s1,rtol=1e-13,atol=1e-13)
lag[0]=2;run(new,s1,d1,.1,(1,ptr(ref),ptr(ce),ptr(cb)));assert np.isclose(d1[0,3],.0015) and not np.array_equal(d1[:,2:5],dist)
print('A7 CACHE PASS: original parity at refresh, all fallbacks, slip, live velocity/k, fixed distances between refreshes, changed distances on refresh')
# Flat ground extrusion on adjacent triangles, exact 3-layer volume and interface conformity.
X=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[0.,0.,1.],[1.,0.,1.],[1.,1.,1.],[0.,1.,1.]])
F={k:np.array(v,dtype=np.int32) for k,v in {'ground':[[0,1,2],[0,2,3]],'mirror_plane':[[0,1,5],[0,5,4]],'tunnel_side1':[[2,3,7],[2,7,6]],'inlet':[[0,3,7],[0,7,4]],'outlet':[[1,2,6],[1,6,5]],'tunnel_roof':[[4,5,6],[4,6,7]]}.items()}
XX,_,names,top,shell,ext,core,h=p.inflate(X,F,.0048,1.2);assert len(shell)==18 and np.isclose(p.det(XX,shell).sum()/6,h[-1]);assert np.array_equal(p.key(p.boundary(shell)[0]),p.key(np.concatenate([np.asarray(v) for v in ext.values()]+core)))
ext={k:np.asarray(v) for k,v in ext.items()};ext['tunnel_roof']=core[0];YY,EE,FF=p.mirror(XX,shell,ext);assert np.all(p.det(YY,EE)>0) and np.array_equal(p.key(p.boundary(EE)[0]),p.key(np.concatenate(list(FF.values()))));assert np.isclose(p.det(YY,EE).sum()/6,2*h[-1])
print('A7 LAYER PASS: three layers, 3 tets/prism, conforming diagonals, exact reflection, positive volumes')
