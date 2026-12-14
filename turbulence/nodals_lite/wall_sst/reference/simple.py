import numpy as np
from scipy.sparse import diags, coo_matrix
from scipy.sparse.linalg import cg, LinearOperator
from scipy.linalg import cho_factor, cho_solve
from numba import njit
@njit(cache=True)
def block_sweep(rp,ci,av,inv,b,u,omega):
 n=len(u)//3
 for i in range(n):
  r=np.empty(3)
  for a in range(3):
   row=a*n+i; s=b[row]
   for j in range(rp[row],rp[row+1]): s-=av[j]*u[ci[j]]
   r[a]=s
  for a in range(3):
   d=0.
   for c in range(3): d+=inv[i,a,c]*r[c]
   u[a*n+i]+=omega*d
@njit(cache=True)
def scalar_sweeps(rp,ci,av,diag,b,u,omega,sweeps):
 n=len(u)//3
 for a in range(3):
  for sweep in range(sweeps):
   for i in range(a*n,(a+1)*n):
    s=b[i]
    for j in range(rp[i],rp[i+1]): s-=av[j]*u[ci[j]]
    u[i]+=omega*s/diag[i]
class AMG:
 def __init__(self,A): self.P=[]; self.update(A,True)
 def update(self,A,build=False):
  self.A=[]; level=0
  while True:
   A=A.tocsr(); d=A.diagonal(); self.A.append(A)
   if len(d)<=24 or (not build and level==len(self.P)): break
   if build:
    n=len(d); groups=np.full(n,-1,int); count=0
    for i in range(n):
     if groups[i]>=0: continue
     groups[i]=count; inds=A.indices[A.indptr[i]:A.indptr[i+1]]; vals=A.data[A.indptr[i]:A.indptr[i+1]]; mask=(groups[inds]<0)&(inds!=i); ids=inds[mask]
     if len(ids):
      v=np.abs(vals[mask])/np.sqrt(d[ids]*d[i]); groups[ids[np.argsort(-v)[:5]]]=count
     count+=1
    if count>=.9*n: break
    T=coo_matrix((np.ones(n),(np.arange(n),groups)),shape=(n,count)).tocsr(); rho=np.max(np.asarray(abs(diags(1/d)@A).sum(axis=1)).ravel()); P=(T-(.9/rho)*(diags(1/d)@A@T)).tocsr(); self.P.append(P)
   P=self.P[level]; A=(P.T@A@P).tocsr(); A=(A+A.T)*.5; level+=1
  self.coarse=cho_factor(self.A[-1].toarray()); self.D=[(.85/max(1,np.max(np.asarray(abs(diags(1/a.diagonal())@a).sum(axis=1)).ravel())))/a.diagonal() for a in self.A]
 def cycle(self,b,l=0):
  if l==len(self.A)-1: return cho_solve(self.coarse,b)
  A=self.A[l]; P=self.P[l]; d=self.D[l]; x=np.zeros_like(b,dtype=float)
  for _ in range(2): x+=d*(b-A@x)
  x+=P@self.cycle(P.T@(b-A@x),l+1)
  for _ in range(2): x+=d*(b-A@x)
  return x
class Simple:
 def __init__(self,B,mode='coupled',sweeps=4,omega=.9,alpha_p=.8,pressure_rtol=.1,pressure_cap=20):
  self.B=B.tocsr(); self.mode=mode; self.sweeps=sweeps; self.omega=omega; self.ap=alpha_p; self.prtol=pressure_rtol; self.pcap=pressure_cap; self.amg=None
 def update(self,H,nv):
  self.A=H[:nv,:nv].tocsr(); self.G=H[:nv,nv:].tocsr(); self.D=H[nv:,:nv].tocsr(); self.C=-H[nv:,nv:].tocsr(); self.diag=self.A.diagonal(); n=nv//3; ix=np.arange(n); blocks=np.empty((n,3,3))
  for a in range(3):
   for c in range(3): blocks[:,a,c]=np.asarray(self.A[ix+a*n,ix+c*n]).ravel()
  self.inv=np.linalg.inv(blocks); self.Q=diags(1/self.diag); S=(self.C+self.B@self.Q@self.B.T).tocsr(); self.S=(S+S.T)*.5
  if self.amg is None: self.amg=AMG(self.S)
  else: self.amg.update(self.S)
  self.M=LinearOperator(self.S.shape,matvec=self.amg.cycle,dtype=float)
 def step(self,u,p,f,g):
  b=f-self.G@p; ustar=u.copy(); r0=np.linalg.norm(b-self.A@ustar)
  if self.mode=='coupled':
   for _ in range(self.sweeps): block_sweep(self.A.indptr,self.A.indices,self.A.data,self.inv,b,ustar,self.omega)
  else: scalar_sweeps(self.A.indptr,self.A.indices,self.A.data,self.diag,b,ustar,self.omega,self.sweeps)
  mrel=np.linalg.norm(b-self.A@ustar)/max(r0,1e-30); rp=self.D@ustar-self.C@p-g; cnt=[0]
  def cb(_):cnt[0]+=1
  dp,info=cg(self.S,rp,M=self.M,rtol=self.prtol,atol=0,maxiter=self.pcap,callback=cb); pr=np.linalg.norm(self.S@dp-rp)/max(np.linalg.norm(rp),1e-30)
  return ustar-self.ap*(self.Q@(self.B.T@dp)),p+self.ap*dp,mrel,pr,cnt[0],info
