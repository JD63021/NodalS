#!/usr/bin/env python3
"""Independent CPU FE verification: real meshes, exact face moments, two-cell saddle LU."""
import numpy as np
from scipy.linalg import block_diag, null_space, solve
from itertools import permutations
from pathlib import Path
rng=np.random.default_rng(42)
faces=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])

def geom(x,t,wall):
    # Match boundary triangles to owner and orient outward, not file ordering.
    wmap={tuple(sorted(f)):i for i,f in enumerate(wall)}
    owner=np.full(len(wall),-1); opp=np.empty(len(wall),int)
    for c,cell in enumerate(t):
        for j,ff in enumerate(faces):
            k=wmap.get(tuple(sorted(cell[ff])))
            if k is not None:
                assert owner[k]==-1; owner[k]=c; opp[k]=cell[j]
    assert np.all(owner>=0)
    q=x[wall]; cross=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); area=np.linalg.norm(cross,axis=1)/2
    n=cross/(2*area[:,None]); flip=np.einsum('ij,ij->i',n,x[opp]-q[:,0])>0;n[flip]*=-1
    return n,area

def projectors(nv,wall,n,area):
    acc=np.zeros((nv,3)); weight=np.zeros(nv); gram=np.zeros((nv,3,3));
    for j in range(3):
        np.add.at(acc,wall[:,j],area[:,None]*n);np.add.at(weight,wall[:,j],area)
        np.add.at(gram,wall[:,j],n[:,:,None]*n[:,None,:])
    ids=np.flatnonzero(weight); ratio=np.linalg.norm(acc[ids],axis=1)/weight[ids];assert min(ratio)>1e-10
    avg=np.zeros_like(acc);avg[ids]=acc[ids]/np.linalg.norm(acc[ids],axis=1)[:,None]
    P=np.broadcast_to(np.eye(3),(nv,3,3)).copy();P[ids]-=avg[ids,:,None]*avg[ids,None,:]
    # SVD directly on incident normal rows, not square-root of noisy Gram eigenvalues.
    inc=[[] for _ in range(nv)]
    for f,nf in zip(wall,n):
        for i in f:inc[i].append(nf)
    E=np.broadcast_to(np.eye(3),(nv,3,3)).copy();rank=[]
    for i in ids:
        Z=null_space(np.array(inc[i]),rcond=1e-10);E[i]=Z@Z.T;rank.append(3-Z.shape[1])
    return ids,avg,P,E,np.array(rank),ratio

def read(path):
    l=Path(path).read_text().splitlines();i=l.index('$Nodes');nv=int(l[i+1]);arr=[s.split() for s in l[i+2:i+2+nv]];ids={int(a[0]):k for k,a in enumerate(arr)};x=np.array([a[1:] for a in arr],float);i=l.index('$Elements');nt=int(l[i+1]);t=[];w=[]
    for s in l[i+2:i+2+nt]:
        a=list(map(int,s.split()));nodes=[ids[k] for k in a[3+a[2]:]]
        if a[1]==4:t.append(nodes)
        if a[1]==2 and a[3]==3:w.append(nodes)
    return x,np.array(t),np.array(w)

def audit(path):
    x,t,w=read(path);n,A=geom(x,t,w);ids,avg,P,E,r,ratio=projectors(len(x),w,n,A)
    ang=np.degrees(np.arccos(np.clip(np.einsum('fij,fj->fi',avg[w],n),-1,1)))
    print(f'M1 {path} tets={len(t)} vertices={len(x)} wall_faces={len(w)} wall_nodes={len(ids)} rank1_2_3={np.bincount(r,minlength=4)[1:].tolist()} max_angle_deg={ang.max():.8f} min_normal_ratio={min(ratio):.8f}')
    for name,J in [('mean_bf3',np.broadcast_to(np.eye(3),P.shape)),('averaged',P),('exact_face',E)]:
        idem=np.max(abs(J@J-J));sym=np.max(abs(J-J.transpose(0,2,1)));assert max(idem,sym)<1e-12
        z=rng.normal(size=(len(x),3)) if name=='mean_bf3' else z
        a=np.einsum('nij,nj->ni',J,z);s=np.einsum('fij,fj->fi',a[w],n);bn=-20/27*s.sum(1)
        mean=s.mean(1)+.45*bn
        # Exact squared normal trace integral, normalized by face area:
        # E[lambda_i^2]=1/6, E[lambda_i lambda_j]=1/12,
        # E[lambda_i b]=3/20, E[b^2]=729/2520.
        rms2=(np.sum(s*s,1)+s.sum(1)**2)/12+0.3*bn*s.sum(1)+(729/2520)*bn**2
        rms=np.sqrt(np.maximum(0,np.dot(A,rms2)/A.sum()));nod=np.max(abs(np.sum(a[ids]*avg[ids],1)))
        assert max(abs(mean))<1e-12
        if name!='mean_bf3':assert nod<1e-11
        if name=='exact_face':assert np.max(abs(s))<1e-8
        print(f'M2 {name} P2err={idem:.3e} avg_node_max={nod:.3e} planar_node_max={np.max(abs(s)):.3e} face_mean_max={np.max(abs(mean)):.3e} trace_rms={rms:.3e}')
    Q,_=np.linalg.qr(rng.normal(size=(3,3)));_,_,Pr,Er,rr,_=projectors(len(x),w[:,::-1],n@Q,A)
    assert np.max(abs(Pr-Q.T@P@Q))<1e-12 and np.max(abs(Er-Q.T@E@Q))<1e-8 and np.array_equal(r,rr)
    print('M1 rotation and vertex permutation PASS')

def small():
    # Two affine tets, shared face, two different walls and open other faces.
    x=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],float);t=np.array([[0,1,2,3],[0,2,1,4]]);w=np.array([[0,1,3],[0,2,4]])
    n,A=geom(x,t,w);ids,avg,P,E,r,_=projectors(len(x),w,n,A)
    fm={};conn=[]
    for c in t:
        conn.append(list(c)+[fm.setdefault(tuple(sorted(c[f])),len(x)+len(fm)) for f in faces])
    nv=len(x)+len(fm);nd=3*nv;K=np.zeros((nd,nd));B=np.zeros((2,nd));Bn=B.copy();
    from numpy.polynomial.legendre import leggauss
    q,ww=leggauss(6);q=(q+1)/2;ww=ww/2
    for c,cell in enumerate(t):
        G=np.linalg.inv(np.c_[np.ones(4),x[cell]])[1:,:].T;det=abs(np.linalg.det((x[cell[1:]]-x[cell[0]]).T));L=np.zeros((8,8));D=np.zeros((8,3))
        for i,u in enumerate(q):
            for j,v in enumerate(q):
                for k,z in enumerate(q):
                    lam=np.array([1-u,u*(1-v),u*v*(1-z),u*v*z]);wt=ww[i]*ww[j]*ww[k]*u*u*v*det
                    ph=np.r_[lam,27*np.prod(lam[faces],axis=1)];gr=np.vstack([G,[27*sum(lam[f[(a+1)%3]]*lam[f[(a+2)%3]]*G[f[a]] for a in range(3)) for f in faces]])
                    L+=wt*(gr@gr.T+np.outer(ph,ph));D+=wt*gr
        dof=np.array(conn[c]);idx=(3*dof[:,None]+np.arange(3)).ravel();K[np.ix_(idx,idx)]+=np.kron(L,np.eye(3));B[c,idx]=D.ravel()
    T=np.eye(nd);Bn=B.copy()
    for f,nf,af in zip(w,n,A):
        b=fm[tuple(sorted(f))];sl=slice(3*b,3*b+3);N=np.outer(nf,nf);T[sl,sl]=np.eye(3)-N
        for j in f:T[sl,3*j:3*j+3]=-20/27*N
        c=next(c for c,cell in enumerate(t) if set(f)<=set(cell));Bn[c,sl]-=.45*af*nf
        for j in f:Bn[c,3*j:3*j+3]-=af/3*nf
    assert np.max(abs(B@T-Bn))<1e-12
    for name,J in [('mean_bf3',np.broadcast_to(np.eye(3),P.shape)),('averaged',P),('exact_face',E)]:
        Jfull=block_diag(*J,*([np.eye(3)]*(nv-len(x))));R=T@Jfull
        # Independent active restriction via SVD of the full physical map.
        U,s,V=np.linalg.svd(R);Z=V[s>1e-10].T;Q=Z@Z.T
        Ared=R.T@K@R;Br=B@R;assert np.linalg.norm(Br-Bn@Jfull)<1e-12
        scale=max(np.diag(Ared));Ac=Ared+scale*(np.eye(nd)-Q)
        f=rng.normal(size=nd);g=np.array([.12,-.08]);rhs=R.T@f
        S=np.block([[Ac,-Br.T],[Br,np.zeros((2,2))]]);Sr=np.block([[Z.T@Ared@Z,-Z.T@Br.T],[Br@Z,np.zeros((2,2))]])
        sol=solve(S,np.r_[rhs,g]);ref=solve(Sr,np.r_[Z.T@rhs,g]);err=np.linalg.norm(R@sol[:nd]-R@Z@ref[:-2])/np.linalg.norm(R@Z@ref[:-2]);perr=np.linalg.norm(sol[nd:]-ref[-2:]);schur=Br@solve(Ac,Br.T,assume_a='pos');eig=np.linalg.eigvalsh(schur)
        assert err<1e-10 and perr<1e-10 and min(eig)>0
        # Shared face: the common P1 and BF3 coefficients coincide by construction.
        p=R@sol[:nd];sf=tuple(sorted(set(t[0])&set(t[1])));a=p.reshape(-1,3);l=np.array([.2,.3,.5]);trace=l@a[list(sf)]+27*np.prod(l)*a[fm[sf]];assert np.all(np.isfinite(trace))
        print(f'M3 {name} active={Z.shape[1]} B_rank={np.linalg.matrix_rank(Br)} Schur_min={min(eig):.6e} velocity_rel={err:.3e} pressure_abs={perr:.3e} continuity={np.linalg.norm(Br@sol[:nd]-g):.3e} PASS')
if __name__=='__main__':
    import sys
    for path in sys.argv[1:] or ['PIPE50_GLOBALSYM_Y150.msh','SUDO90_MIRROR_Y150.msh']:audit(path)
    small();print('CPU M1-M3 PASS (independent reference; not native CUDA)')
