#!/usr/bin/env python3
"""General 3D Delaunay fixture, reusing the archived Python reference expressions."""
import argparse, pathlib, subprocess, sys, itertools as it, textwrap, numpy as np
from scipy.spatial import Delaunay
from numpy.polynomial.legendre import leggauss
from scipy.sparse import bmat
from compare import ROOT, compare
from mms import scatter

def fixture(out, single=False):
    rng=np.random.default_rng(413)
    # Real 3D Delaunay, not an extruded 2D triangulation. Elongation in z.
    X=np.vstack([np.array(list(it.product([0.,1.],repeat=3))),rng.uniform(.08,.92,(80,3))]);X[:,2]*=12
    if single:X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,12.]])
    E=np.array([[0,1,2,3]]) if single else Delaunay(X).simplices.copy(); J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); neg=np.linalg.det(J)<0; E[neg,1:3]=E[neg,1:3][:,::-1];J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); V=np.linalg.det(J)/6; assert min(V)>0
    I=np.linalg.inv(J);g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),I); metric=np.einsum('eai,eaj->eij',I,I);g2=np.sum(I.sum(1)**2,axis=1);metric2=np.sum(metric**2,axis=(1,2));gg=np.einsum('eia,eja->eij',g,g);n=len(X);ne=len(E);U=np.concatenate([E+a*n for a in range(3)],axis=1);nu=2e-5;gd=supg=pspg=1.;bf=True;eye=np.eye(3);faces={}
    for e,ids in enumerate(E):
        for f in it.combinations(range(4),3):faces.setdefault(tuple(sorted(ids[list(f)])),[]).append((e,f))
    wf=[]; mask=np.zeros(ne,np.int32)
    # x/y planes are physical walls; z planes remain inlet/outlet.
    for ix,own in faces.items():
        if len(own)!=1:continue
        pts=X[list(ix)]
        if not any(np.allclose(pts[:,a],s) for a in [0,1] for s in [0.,1.]):continue
        e,f=own[0];pts=X[E[e,list(f)]];cr=np.cross(pts[1]-pts[0],pts[2]-pts[0]);ar=np.linalg.norm(cr)/2;normal=cr/(2*ar);delta=pts.mean(0)-X[E[e]].mean(0)
        if normal@delta<0:normal=-normal
        wf.append((e,list(f),ar,normal,normal@delta));mask[e]|=1<<next(a for a in range(4) if a not in f)
    we=np.array([v[0] for v in wf]);wi=np.array([v[1] for v in wf]);wa=np.array([v[2] for v in wf]);wn=np.array([v[3] for v in wf]);wy=np.array([v[4] for v in wf]);wnodes=E[we[:,None],wi];coeff=np.zeros((len(wf),12));
    for j in range(len(wf)):
        for a in range(3):coeff[j,4*a+wi[j]]=-(20/27)*wn[j,a]
    wall=np.zeros(n,bool);wall[wnodes.ravel()]=True;inlet=np.zeros(n,bool);tau=np.ones(n);taui=1.;x=np.r_[rng.normal(0,.04,2*n),rng.uniform(.8,1.2,n),np.zeros(n)];nut=nu*rng.uniform(.5,3,n);k=rng.uniform(.002,.005,n)
    src=(ROOT/'reference/rans.py').read_text(); ns=dict(globals(),**locals());
    # Extract verbatim reference basis, quadrature, wall-state and momentum assembly.
    for start,end in [(' def basis(N):',' flux=lambda'),(' def wallstate(x,k):',' def fields('),(' def flow(x,nut,fr,beta,ut):',' scalar_stats=[]')]:
        i=src.index(start);j=src.index(end,i);exec(textwrap.dedent(src[i:j]),ns)
    fr,beta,ut,tb=ns['wallstate'](x,k);H,f=ns['flow'](x,nut,fr,beta,ut);Bfull=ns['Bfull']
    speed=np.linalg.norm(ut,axis=1);lam=np.exp(-wy*np.sqrt(np.maximum(k[E[we]].mean(1),1e-12))/nu/10);om=lam*6*nu/(.075*wy**2)+(1-lam)*fr/(.3*.4*wy);states=np.zeros((ne,4,8))
    for i,(e,ii,*_) in enumerate(wf):states[e,next(a for a in range(4) if a not in ii)]=np.r_[ut[i],speed[i],fr[i],beta[i],fr[i]*wy[i]/nu,om[i]]
    with open(out,'wb') as file:
        np.array([n,ne,1],np.int32).tofile(file);np.array([nu,gd,supg,pspg],np.float64).tofile(file);X.astype(np.float64).tofile(file);np.c_[E,mask].astype(np.int32).tofile(file);x[:3*n].astype(np.float64).tofile(file);nut.astype(np.float64).tofile(file);k.astype(np.float64).tofile(file)
    print('Delaunay multi-wall cells=',sum(int(a).bit_count()>1 for a in mask),'max/min volume ratio=',max(V)/min(V),flush=True)
    return n,ne,[H[:3*n,:3*n],Bfull,H[3*n:,:3*n],H[:3*n,3*n:],-H[3*n:,3*n:]],f[:3*n],states
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--gpu',action='store_true');p.add_argument('--out',default='audit_results');a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(exist_ok=True,parents=True)
    for name,single in [('delaunay',False),('two_wall_tet',True)]:
        inp=out/(name+'.bin');print('CASE',name,flush=True);n,ne,ref,rhs,states=fixture(inp,single)
        for mode in ['cpu','gpu'] if a.gpu else ['cpu']:
            dest=out/(name+'_'+mode+'.bin');subprocess.run([str(pathlib.Path(a.exe).resolve()),str(inp),str(dest),mode],check=True);compare(dest,n,ne,ref,rhs,states)
