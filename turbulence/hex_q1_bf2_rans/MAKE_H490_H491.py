#!/usr/bin/env python3
"""Nondimensional Choi square duct, identical graded section for both sweeps."""
from pathlib import Path
import numpy as np,json,itertools
from scipy.optimize import brentq
root=Path(__file__).resolve().parent
D=.0889; R=3.375; Re=72600.; nu=1/Re; f=.02
for _ in range(100): f=(-2*np.log10(2.51/(Re*np.sqrt(f))))**-2
ut=np.sqrt(f/8); dy=100*nu/ut
n=20; g=brentq(lambda g:dy*sum(g**np.arange(n//2))-.5,.01,5.)
h=np.r_[-.5,-.5+np.cumsum(dy*g**np.arange(n//2))];h[-1]=0;h=np.r_[h,-h[-2::-1]]
xy=np.array(list(itertools.product(h,h))); N=len(xy); ids=np.arange(N).reshape(n+1,n+1)
q=np.array([[ids[i,j],ids[i+1,j],ids[i+1,j+1],ids[i,j+1]] for i in range(n) for j in range(n)])
rim=np.array([ids[i,j] for i,j in [(i,0) for i in range(n)]+[(n,j) for j in range(n)]+[(i,n) for i in range(n,0,-1)]+[(0,j) for j in range(n,0,-1)]])
def sweep(name,cent,theta,x,**kw):
 norm=np.c_[-np.sin(theta),np.cos(theta),np.zeros(len(theta))];pts=(cent[:,None,:]+xy[None,:,0,None]*norm[:,None,:]+xy[None,:,1,None]*[0,0,1]).reshape(-1,3);nz=len(theta)-1;el=np.vstack([np.c_[q+k*N,q+(k+1)*N] for k in range(nz)])
 faces=[]
 for a in q:faces.extend([(1,a[::-1]),(2,a+nz*N)])
 for k in range(nz):
  for a,b in zip(rim,np.roll(rim,-1)):faces.append((3,np.array([a+k*N,b+k*N,b+(k+1)*N,a+(k+1)*N])))
 # Positive determinant and scaled Jacobian at corners and all 27 Gauss points.
 X=pts[el];sg=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
 mn=1e99;sc=1e99
 for r in list(itertools.product([-1,1],repeat=3))+list(itertools.product([-np.sqrt(.6),0,np.sqrt(.6)],repeat=3)):
  F=1+sg*r;G=np.stack([sg[:,i]*F[:,(i+1)%3]*F[:,(i+2)%3]/8 for i in range(3)],axis=1);J=np.einsum('eid,ia->eda',X,G);det=np.linalg.det(J);mn=min(mn,det.min());sc=min(sc,(det/np.prod(np.linalg.norm(J,axis=1),axis=1)).min())
 assert mn>0
 p=root/'meshes'/f'{name}.msh';p.parent.mkdir(exist_ok=True)
 with p.open('w') as o:
  o.write(f'$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(pts)}\n')
  for i,v in enumerate(pts,1):o.write(f'{i} '+' '.join(f'{a:.17g}' for a in v)+'\n')
  o.write(f'$EndNodes\n$Elements\n{len(faces)+len(el)}\n')
  for i,(tag,v) in enumerate(faces,1):o.write(f'{i} 3 2 {tag} {tag} '+' '.join(str(int(a)+1) for a in v)+'\n')
  for i,v in enumerate(el,len(faces)+1):o.write(f'{i} 5 2 4 4 '+' '.join(str(int(a)+1) for a in v)+'\n')
  o.write('$EndElements\n')
 np.savez(p.with_suffix('.npz'),section=xy,quad=q,rim=rim,x=x,centers=cent,theta=theta,grid=h,**kw)
 info=dict(hexes=len(el),nodes=len(pts),wall_faces=nz*len(rim),wall_cells=nz*(4*n-4),min_det=float(mn),min_scaled_jacobian=float(sc),wall_thickness_over_D=dy,nominal_centroid_yplus=dy*.5*ut/nu,section_area=1.,Re=Re,nu=nu,**kw);p.with_suffix('.json').write_text(json.dumps(info,indent=2));print(name,info)
x=np.linspace(0,100,61); sweep('H490_SQUARE100D_Y50',np.c_[x-100,np.zeros((len(x),2))],np.zeros(len(x)),x,up=60,bend=0,down=0)
up,nb,down=16,72,20;lead=np.linspace(-1/D,0,up+1);th=np.linspace(0,np.pi,nb+1)[1:];out=np.linspace(0,.4/D,down+1)[1:];cent=np.vstack([np.c_[lead,np.zeros((len(lead),2))],np.c_[R*np.sin(th),R*(1-np.cos(th)),np.zeros(len(th))],np.c_[-out,np.full(len(out),2*R),np.zeros(len(out))]])
a=np.r_[np.zeros(len(lead)),th,np.full(len(out),np.pi)];s=np.r_[lead,R*th,R*np.pi+out];sweep('H491_CHOI180_Y50',cent,a,s,up=up,bend=nb,down=down)
