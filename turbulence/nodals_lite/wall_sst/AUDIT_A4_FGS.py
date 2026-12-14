#!/usr/bin/env python3
import argparse
import numpy as np
from scipy.sparse import diags,csr_matrix
from scipy.sparse.linalg import bicgstab,LinearOperator
from a4_scalar_fgs import FGS
p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cpu','gpu'],default='cpu');p.add_argument('--lib');a=p.parse_args()
f=FGS(a.backend,1,a.lib);rng=np.random.default_rng(128)
# Nonsymmetric, diagonally dominant advection-diffusion-reaction stencil.
n=256;A=diags([-1.7*np.ones(n-1),3.05*np.ones(n),-1.2*np.ones(n-1)],[-1,0,1],format='csr');b=rng.normal(size=n)
M,_,nc=f.pack(A);off,ids=next(iter(f.cache.values()))[1:];P=A[ids][:,ids].toarray();x=f.apply(A,b);ref=np.linalg.solve(np.tril(P),b[ids]);assert np.allclose(x[ids],ref,rtol=1e-12,atol=1e-12)
# Confirm fixed linear map, zero input, and no carried state.
c=rng.normal(size=n);assert np.allclose(f.apply(A,b+c),x+f.apply(A,c),rtol=1e-12,atol=1e-12);assert np.all(f.apply(A,np.zeros(n))==0)
old=rng.normal(size=n);y,it,r=f.solve(A,b,old,1e-10,500);true=np.linalg.norm(b-A@y)/np.linalg.norm(b-A@old);assert abs(r-true)<1e-12 and true<=1e-10
# Compare to diagonal on the same nonzero starting vector and initial-residual normalization.
count=[0];z,info=bicgstab(A,b,x0=old,M=LinearOperator(A.shape,matvec=lambda v:v/A.diagonal()),rtol=0,atol=1e-10*np.linalg.norm(b-A@old),maxiter=500,callback=lambda v:count.__setitem__(0,count[0]+1));assert info==0
print('FGS AUDIT PASS',dict(backend=a.backend,colors=nc,fgs_iterations=it,jacobi_callback_iterations=count[0],true_rtol=true))
# one-sided sparsity (verify symmetrization of the structural graph)
B=csr_matrix(np.array([[4.,-1,0],[0,3,-1],[-.3,0,2.]]));z,it,r=f.solve(B,np.ones(3),np.zeros(3),1e-12,100);assert np.linalg.norm(B@z-1)<1e-11
print('FGS ASYMMETRIC GRAPH AUDIT PASS')
