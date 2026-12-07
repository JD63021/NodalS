#!/usr/bin/env python3
"""Independent reconstruction of the physical BF2 velocity; no nodal-Q1 surrogate."""
import numpy as np, pathlib, sys, json
from itertools import product
S=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
F=[[0,3,7,4],[1,2,6,5],[0,1,5,4],[3,2,6,7],[0,1,2,3],[4,5,6,7]]
def read(mesh):
 l=pathlib.Path(mesh).read_text().splitlines();i=l.index('$Nodes');n=int(l[i+1]);v=np.array([list(map(float,x.split())) for x in l[i+2:i+2+n]]);ids={int(r[0]):j for j,r in enumerate(v)};i=l.index('$Elements');cells=[];walls=[]
 for line in l[i+2:i+2+int(l[i+1])]:
  a=list(map(int,line.split()));nodes=[ids[t] for t in a[3+a[2]:]]
  if a[1]==5:cells.append(nodes)
  elif a[1]==3 and a[3]==3:walls.append(tuple(sorted(nodes)))
 cells=np.array(cells);lookup={tuple(sorted(h[f])):(e,k//2,2*(k%2)-1) for e,h in enumerate(cells) for k,f in enumerate(F)}
 return v[:,1:],cells,[lookup[f] for f in walls]
def geom(X,r):
 f=1+S*r;N=np.prod(f,axis=1)/8;g=np.stack([S[:,a]*np.prod(f[:,[j for j in range(3) if j!=a]],axis=1)/8 for a in range(3)],axis=1);J=np.einsum('eid,ia->eda',X,g);det=np.linalg.det(J);assert np.min(det)>0;I=np.linalg.inv(J);return N,g,det,I
def bubble(r,a,s):
 p=1-r*r;dp=-2*r;p[a]=.5*(1+s*r[a]);dp[a]=.5*s;return np.prod(p),np.array([dp[k]*np.prod(p[[j for j in range(3) if j!=k]]) for k in range(3)])
def correction_coefficients(X,U,walls):
 q,w=np.polynomial.legendre.leggauss(6);corr=[]
 for a,s in product(range(3),[-1,1]):
  e=np.array([i for i,aa,ss in walls if (aa,ss)==(a,s)],dtype=int)
  if not len(e):continue
  xx=X[e];uu=U[e];area=np.zeros((len(e),3));ba=area.copy();flux=np.zeros(len(e))
  for i,j in product(range(6),repeat=2):
   r=np.zeros(3);r[a]=s;r[(a+1)%3]=q[i];r[(a+2)%3]=q[j];N,g,det,I=geom(xx,r);n=s*det[:,None]*I[:,a,:];b,_=bubble(r,a,s);wt=w[i]*w[j];v=np.einsum('i,eid->ed',N,uu);area+=wt*n;ba+=wt*b*n;flux+=wt*np.einsum('ed,ed->e',v,n)
  d=area/np.linalg.norm(area,axis=1)[:,None];alpha=-flux/np.einsum('ed,ed->e',ba,d);corr.append((e,a,s,alpha[:,None]*d))
 return corr

def audit(mesh,out):
 x,h,walls=read(mesh);X=x[h];U=np.loadtxt(pathlib.Path(out)/'velocity.csv',delimiter=',',skiprows=1)[:,3:][h];q,w=np.polynomial.legendre.leggauss(6);corr=[];maxmean=0.;maxabs=0.;peak=0.;net=0.;totalabs=0.;area0=0.
 for a,s in product(range(3),[-1,1]):
  e=np.array([i for i,aa,ss in walls if (aa,ss)==(a,s)],dtype=int)
  if not len(e):continue
  xx=X[e];uu=U[e];area=np.zeros((len(e),3));ba=area.copy();flux=np.zeros(len(e));ar=flux.copy();samples=[]
  for i,j in product(range(6),repeat=2):
   r=np.zeros(3);r[a]=s;r[(a+1)%3]=q[i];r[(a+2)%3]=q[j];N,g,det,I=geom(xx,r);n=s*det[:,None]*I[:,a,:];b,_=bubble(r,a,s);wt=w[i]*w[j];v=np.einsum('i,eid->ed',N,uu);area+=wt*n;ba+=wt*b*n;flux+=wt*np.einsum('ed,ed->e',v,n);ar+=wt*np.linalg.norm(n,axis=1);samples.append((b,n,wt,v))
  d=area/np.linalg.norm(area,axis=1)[:,None];alpha=-flux/np.einsum('ed,ed->e',ba,d);delta=alpha[:,None]*d;corr.append((e,a,s,delta));fl=np.zeros(len(e));ab=fl.copy()
  for b,n,wt,v in samples:
   un=np.einsum('ed,ed->e',v+b*delta,n);fl+=wt*un;ab+=wt*np.abs(un);peak=max(peak,float(np.max(np.abs(un)/np.linalg.norm(n,axis=1))))
  maxmean=max(maxmean,float(np.max(np.abs(fl)/ar)));maxabs=max(maxabs,float(np.max(ab/ar)));net+=fl.sum();totalabs+=ab.sum();area0+=ar.sum()
 q,w=np.polynomial.legendre.leggauss(4);volume=div2=absdiv=mx=0.
 for ii in product(range(4),repeat=3):
  r=q[list(ii)];N,g,det,I=geom(X,r);grad=np.einsum('ia,ead->eid',g,I);div=np.einsum('eid,eid->e',U,grad)
  for e,a,s,delta in corr:
   b,bg=bubble(r,a,s);div[e]+=np.einsum('ed,ead,a->e',delta,I[e],bg)
  wt=det*np.prod(w[list(ii)]);volume+=wt.sum();div2+=np.dot(wt,div**2);absdiv+=np.dot(wt,np.abs(div));mx=max(mx,float(np.max(np.abs(div))))
 result=dict(wall_faces=len(walls),max_abs_face_mean_normal=maxmean,wall_net_flux=net,wall_abs_flux=totalabs,wall_mean_abs_normal=totalabs/area0,max_face_mean_abs_normal=maxabs,wall_peak_gauss_normal=peak,volume=volume,div_rms=np.sqrt(div2/volume),div_abs_mean=absdiv/volume,div_max_at_gauss=mx)
 (pathlib.Path(out)/'bf2_metrics.json').write_text(json.dumps(result,indent=2));print('BF2_PHYSICAL_AUDIT',json.dumps(result));return result
if __name__=='__main__':audit(sys.argv[1],sys.argv[2])
