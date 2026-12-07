#!/usr/bin/env python3
import numpy as np, pathlib as P, sys,json,configparser
from itertools import product
from BF2_AUDIT import read,geom,audit
mesh,out=map(P.Path,sys.argv[1:]);x,h,walls=read(mesh);X=x[h];U=np.loadtxt(out/'velocity.csv',delimiter=',',skiprows=1)[:,3:];p=np.loadtxt(out/'solution.txt')[-len(x):];l=mesh.read_text().splitlines();i=l.index('$Nodes');ids={int(a.split()[0]):j for j,a in enumerate(l[i+2:i+2+len(x)])};i=l.index('$Elements');faces={1:[],2:[]};from BF2_AUDIT import F
lookup={tuple(sorted(z[f])):(e,k//2,2*(k%2)-1) for e,z in enumerate(h) for k,f in enumerate(F)}
for line in l[i+2:i+2+int(l[i+1])]:
 a=list(map(int,line.split()));
 if a[1]==3 and a[3] in faces:faces[a[3]].append(lookup[tuple(sorted(ids[t] for t in a[3+a[2]:]))])
q,w=np.polynomial.legendre.leggauss(4);res={}
for tag,fs in faces.items():
 area=flux=ps=0.;av=np.zeros(3)
 for a,s in product(range(3),[-1,1]):
  e=np.array([i for i,b,c in fs if (b,c)==(a,s)],int)
  if not len(e):continue
  for i,j in product(range(4),repeat=2):
   r=np.zeros(3);r[a]=s;r[(a+1)%3]=q[i];r[(a+2)%3]=q[j];N,g,d,I=geom(X[e],r);n=s*d[:,None]*I[:,a,:]*w[i]*w[j];ar=np.linalg.norm(n,axis=1);vel=np.einsum('i,eid->ed',N,U[h[e]]);flux+=np.einsum('ed,ed->',vel,n);area+=ar.sum();av+=n.sum(axis=0);ps+=np.dot(ar,p[h[e]]@N)
 res[str(tag)]=dict(area=area,flux=flux,mean_pressure=ps/area,area_vector=av.tolist())
res['prescribed_inflow']=float(np.linalg.norm(res['1']['area_vector']));res['net_flux_relative']=(res['1']['flux']+res['2']['flux'])/res['prescribed_inflow'];res['outflow_error_relative']=res['2']['flux']/res['prescribed_inflow']-1;res['pressure_drop']=res['1']['mean_pressure']-res['2']['mean_pressure'];z=np.loadtxt(out/'wall.csv',delimiter=',',skiprows=1,ndmin=2);res['wall_yplus_mean']=float(np.average(z[:,4],weights=z[:,0]));res['wall_traction_vector']=(z[:,0,None]*z[:,[8,9,7]]).sum(axis=0).tolist();res['wall_drag_magnitude_integral']=float(np.dot(z[:,0],z[:,3]**2));(out/'general_metrics.json').write_text(json.dumps(res,indent=2));print('H453_GENERAL',json.dumps(res))
