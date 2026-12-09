import sys,pathlib,ctypes as ct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.sparse import diags,random as sprand
from cached_amg import CachedAMG,pattern
from run_pipe import AMG,ROOT
from native import Native,ElementParams,ptr,P
rng=np.random.default_rng(19);n=450
R=sprand(n,n,density=.018,random_state=rng,format='csr');S=(R.T@R+diags(np.full(n,2.))).tocsr();S2=S+diags(rng.uniform(.1,.5,n))
lib=ct.CDLL(str(ROOT/'build/librans.so'));lib.rans_peak_bytes.restype=ct.c_double;msg=ct.create_string_buffer(1024)
a=CachedAMG(S,lib,msg);b=AMG(S);a.update(S2);b.update(S2)
for l,(x,y) in enumerate(zip(a.A,b.A)):
    err=np.linalg.norm((x-y).data)/np.linalg.norm(y.data);print('AMG level',l,'relative error',err);assert err<1e-12
for l,(x,y) in enumerate(zip(a.D,b.D)):
    err=np.linalg.norm(x-y)/np.linalg.norm(y);print('AMG smoother',l,'relative error',err);assert err<1e-12
# Affine interior tet: exact static molecular and divergence using independent analytic expressions.
X=np.array([[0.,0.,0.],[1.,.1,.2],[.1,1.3,.2],[.2,.2,1.1]]);E=np.array([[0,1,2,3]],np.int32);mask=np.zeros(1,np.int32);nu=.01;native=Native(X,E,mask,ElementParams(nu,1.,1.,1.,1),'gpu' if lib.rans_is_cuda() else 'cpu',np.ones((1,27)),True);u=rng.normal(size=12);k=np.full(4,.1);nut=np.zeros(4);m,_,_=native._flow(u,nut,k,2)
J=(X[1:]-X[0]).T;g=np.vstack([-np.ones(3),np.eye(3)])@np.linalg.inv(J);V=np.linalg.det(J)/6;A=np.empty((12,12));B=np.empty((4,12))
for i in range(12):
    a0,j=divmod(i,4);B[:,i]=-V*g[j,a0]/4
    for l in range(12):
        b0,h=divmod(l,4);A[i,l]=nu*V*((a0==b0)*np.dot(g[j],g[h])+g[j,b0]*g[h,a0]-2/3*g[j,a0]*g[h,b0])
for name,x,y in [('static A',m[0].toarray(),A),('static B',m[1].toarray(),B)]:
    err=np.linalg.norm(x-y)/np.linalg.norm(y);print(name,err);assert err<1e-13
print('PASS native Galerkin and affine static operators')
# Exact interior Galerkin convection and variable-viscosity term, with stabilization disabled.
native.p=ElementParams(nu,0.,0.,0.,1);nut=rng.uniform(0,.01,4);legacy=native._flow(u,nut,k,0)[0];light=native.flow(u,nut,k)[0]
for name,x,y in zip(('A','B','D','G','C'),light,legacy):
    err=np.linalg.norm((x-y).data)/max(np.linalg.norm(y.data),1e-30);print('interior Galerkin',name,err);assert err<1e-12
print('PASS four-point Galerkin exactness on affine interior tet')
