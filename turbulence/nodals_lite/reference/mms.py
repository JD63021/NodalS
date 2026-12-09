import numpy as np, itertools as it, argparse, time, json
from scipy.sparse import coo_matrix,bmat,diags
from scipy.sparse.linalg import splu,gmres,LinearOperator
from numpy.polynomial.legendre import leggauss

def exact(x):
 s=np.sin(np.pi*x); c=np.cos(np.pi*x); u=np.stack([s[...,1]*s[...,2],s[...,2]*s[...,0],s[...,0]*s[...,1]],-1); d=np.zeros(x.shape[:-1]+(3,3))
 for a in range(3):
  b=(a+1)%3; k=(a+2)%3; d[...,a,b]=np.pi*c[...,b]*s[...,k]; d[...,a,k]=np.pi*s[...,b]*c[...,k]
 return u,x.sum(-1)-1.5,d

def scatter(v,r,c,n,m):
 sh=(len(r),r.shape[1],c.shape[1]); return coo_matrix((np.broadcast_to(v,sh).ravel(),(np.broadcast_to(r[:,:,None],sh).ravel(),np.broadcast_to(c[:,None,:],sh).ravel())),shape=(n,m)).tocsr()

def run(n,nu,methods,gd=1,supg=1,pspg=1):
 X=np.array(list(it.product(np.linspace(0,1,n+1),repeat=3))); ids=np.arange(len(X)).reshape((n+1,)*3); E=[]
 for base in it.product(range(n),repeat=3):
  for perm in it.permutations(range(3)):
   a=np.array(base); path=[ids[tuple(a)]]
   for k in perm: a=a.copy(); a[k]+=1; path.append(ids[tuple(a)])
   E.append(path)
 E=np.array(E); J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); neg=np.linalg.det(J)<0; E[neg,1:3]=E[neg,1:3][:,::-1]; J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); V=np.linalg.det(J)/6; I=np.linalg.inv(J); g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),I); metric=np.einsum('eai,eaj->eij',I,I); g2=np.sum(I.sum(1)**2,axis=1); metric2=np.sum(metric**2,axis=(1,2)); gg=np.einsum('eia,eja->eij',g,g)
 xx,ww=leggauss(3); xx=(xx+1)/2; ww=ww/2; N=[]; W=[]
 for i,j,k in it.product(range(3),repeat=3):
  a,b,c=xx[i],xx[j],xx[k]; r=a; s=(1-a)*b; t=(1-a)*(1-b)*c; N.append([1-r-s-t,r,s,t]); W.append(6*ww[i]*ww[j]*ww[k]*(1-a)**2*(1-b))
 N=np.array(N); W=np.array(W); wt=V[:,None]*W; ue,pe,ge=exact(np.einsum('qi,eid->eqd',N,X[E])); force=np.einsum('eqab,eqb->eqa',ge,ue)+2*np.pi**2*nu*ue+1
 npnt=len(X); U=np.concatenate([E+a*npnt for a in range(3)],axis=1); bd=np.any((X==0)|(X==1),axis=1); uf=np.concatenate([np.where(~bd)[0]+a*npnt for a in range(3)]); pf=np.arange(1,npnt); pidx=3*npnt+pf; free=np.r_[uf,pidx]; nv=len(uf)
 u,p,_=exact(X); bc=np.r_[u.T.ravel(),p]; bc[free]=0
 M=scatter(V[:,None,None]*(np.ones((4,4))+np.eye(4))/20,E,E,npnt,npnt); K=scatter(V[:,None,None]*gg,E,E,npnt,npnt); B=scatter(-V[:,None,None]*g.transpose(0,2,1).reshape(-1,1,12)/4,E,U,npnt,3*npnt); Mlu=splu(M.tocsc()); Klu=splu(K[pf][:,pf].tocsc()); Bf=B[pf][:,uf]
 def assemble(x):
  wind=np.einsum('qi,eia->eqa',N,x[:3*npnt].reshape(3,-1).T[E]); adv=np.einsum('eqa,eja->eqj',wind,g); tm=1/np.sqrt(36*nu**2*metric2[:,None]+np.einsum('eqa,eab,eqb->eq',wind,metric,wind)); tc=1/(tm*g2[:,None]); ma=np.einsum('eq,qi,eqj->eij',wt,N,adv); sa=np.einsum('eq,eqi,eqj->eij',wt*tm*supg,adv,adv); gdv=np.sum(wt*tc*gd,axis=1); A=np.zeros((len(E),12,12)); D=np.zeros((len(E),4,12)); G=np.zeros((len(E),12,4)); f=np.zeros((len(E),12)); h=np.zeros((len(E),4))
  for a in range(3):
   ia=slice(4*a,4*a+4); f[:,ia]=np.einsum('eq,qi,eq->ei',wt,N,force[:,:,a])+np.einsum('eq,eqi,eq->ei',wt*tm*supg,adv,force[:,:,a]); h-=np.einsum('eq,ei,eq->ei',wt*tm*pspg,g[:,:,a],force[:,:,a]); D[:,:,ia]=-np.einsum('eq,ei,eqj->eij',wt*tm*pspg,g[:,:,a],adv); G[:,ia,:]=np.einsum('eq,eqi,ej->eij',wt*tm*supg,adv,g[:,:,a])
   for c in range(3):
    ic=slice(4*c,4*c+4); A[:,ia,ic]=nu*V[:,None,None]*(g[:,:,c,None]*g[:,None,:,a]-(2/3)*g[:,:,a,None]*g[:,None,:,c])+gdv[:,None,None]*g[:,:,a,None]*g[:,None,:,c]
    if a==c: A[:,ia,ic]+=nu*V[:,None,None]*gg+ma+sa
  C=scatter(np.sum(wt*tm*pspg,axis=1)[:,None,None]*gg,E,E,npnt,npnt); A=scatter(A,U,U,3*npnt,3*npnt); D=B+scatter(D,E,U,npnt,3*npnt); G=B.T+scatter(G,U,E,3*npnt,npnt); F=nu*K+scatter(ma,E,E,npnt,npnt); rhs=np.r_[np.bincount(U.ravel(),weights=f.ravel(),minlength=3*npnt),np.bincount(E.ravel(),weights=h.ravel(),minlength=npnt)]
  return bmat([[A,G],[D,-C]],format='csr'),rhs,F
 results=[]; ref=None
 for method in methods:
  x=bc.copy(); hist=[]; t=time.perf_counter()
  for k in range(1,81):
   H,b,F=assemble(x); L=H[free][:,free].tocsc(); rhs=(b-H@bc)[free]; count=[0]
   if method=='lu': y=splu(L).solve(rhs); count[0]=1
   else:
    A=H[uf][:,uf].tocsc(); D=H[pidx][:,uf]; C=-H[pidx][:,pidx]; di=1/A.diagonal(); Alu=splu(A); Slu=splu((C+Bf@diags(di)@Bf.T).tocsc())
    def pre(r):
     z=Alu.solve(r[:nv]); q=np.zeros(npnt); q[pf]=D@z-r[nv:]; p=Klu.solve((F@Mlu.solve(q))[pf]); zz=np.r_[z,p]
     if method=='pcd-schur':
      rr=r-L@zz; dp=Slu.solve(-rr[nv:]); zz+=np.r_[-di*(Bf.T@dp),dp]
     return zz
    def cb(_): count[0]+=1
    y,info=gmres(L,rhs,x0=x[free],M=LinearOperator(L.shape,matvec=pre),rtol=1e-9,atol=0,restart=50,maxiter=30,callback=cb,callback_type='pr_norm')
    if info: raise RuntimeError(f'GMRES failed {info}')
   delta=np.linalg.norm(y-x[free])/max(np.linalg.norm(y),1e-30); x[free]+=.8*(y-x[free]); hist.append([k,delta,count[0],float(np.linalg.norm(L@y-rhs)/np.linalg.norm(rhs))])
   if delta<1e-9: break
  H,b,F=assemble(x); res=np.linalg.norm((H@x-b)[free])/np.linalg.norm((b-H@bc)[free]); u=x[:3*npnt].reshape(3,-1).T; p=x[3*npnt:]; uq=np.einsum('qi,eia->eqa',N,u[E]); pq=np.einsum('qi,ei->eq',N,p[E]); dp=pq-pe; dp-=np.sum(wt*dp)/np.sum(wt); div=np.einsum('eia,eia->e',g,u[E]); eu=np.sqrt(np.sum(wt*np.sum((uq-ue)**2,axis=2))); ep=np.sqrt(np.sum(wt*dp**2)); dr=np.sqrt(np.sum(V*div**2))
  if method=='lu': ref=x.copy()
  r=dict(n=n,nodes=npnt,tets=len(E),dofs=len(x),method=method,outer=k,linear_total=sum(h[2] for h in hist),first_linear=hist[0][2],last_delta=delta,residual=res,velocity_L2=eu,pressure_L2=ep,div_L2=dr,seconds=time.perf_counter()-t,relative_to_LU=float(np.linalg.norm(x-ref)/np.linalg.norm(ref)) if ref is not None else None); print(json.dumps(r),flush=True); r['history']=hist; results.append(r)
 return results
if __name__=='__main__':
 a=argparse.ArgumentParser(); a.add_argument('--n',nargs='+',type=int,default=[4,8]); a.add_argument('--nu',type=float,default=.1); a.add_argument('--method',nargs='+',choices=['lu','pcd','pcd-schur'],default=['lu','pcd-schur']); a.add_argument('--graddiv',type=float,default=1); a.add_argument('--supg',type=float,default=1); a.add_argument('--pspg',type=float,default=1); a.add_argument('--output',default='results.json'); z=a.parse_args(); out=[]
 for n in z.n: out+=run(n,z.nu,z.method,z.graddiv,z.supg,z.pspg)
 with open(z.output,'w') as f:json.dump(out,f,indent=2)
