#!/usr/bin/env python3
"""Independent physical divergence audit of full Q1 velocity, 27 Gauss points."""
import numpy as np,sys,pathlib,json
from itertools import product
if (pathlib.Path(sys.argv[2])/'case.ini').exists() and 'wall_normal_mode = bf2_integrated' in (pathlib.Path(sys.argv[2])/'case.ini').read_text():
 from BF2_AUDIT import audit
 audit(sys.argv[1],sys.argv[2]);sys.exit(0)
mesh=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);lines=mesh.read_text().splitlines();i=lines.index('$Nodes');n=int(lines[i+1]);v=np.array([[float(t) for t in l.split()] for l in lines[i+2:i+2+n]]);ids={int(row[0]):j for j,row in enumerate(v)};x=v[:,1:];i=lines.index('$Elements');m=int(lines[i+1]);cells=[]
for line in lines[i+2:i+2+m]:
 a=list(map(int,line.split()))
 if a[1]==5:cells.append([ids[t] for t in a[3+a[2]:]])
X=x[cells];U=np.loadtxt(out/'velocity.csv',delimiter=',',skiprows=1)[:,3:][cells];sig=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
q,w=np.polynomial.legendre.leggauss(3);vol=0.;div2=0.;ab=0.;mx=0.
for ii in product(range(3),repeat=3):
 r=q[list(ii)];f=1+sig*r;grad=np.stack([sig[:,k]*np.prod(f[:,[j for j in range(3) if j!=k]],axis=1)/8 for k in range(3)],axis=1);J=np.einsum('eid,ia->eda',X,grad);det=np.linalg.det(J);assert np.all(det>0);g=np.einsum('ia,ead->eid',grad,np.linalg.inv(J));div=np.einsum('eid,eid->e',U,g);wt=det*np.prod(w[list(ii)]);vol+=wt.sum();div2+=np.dot(wt,div**2);ab+=np.dot(wt,np.abs(div));mx=max(mx,np.max(np.abs(div)))
r=dict(volume=float(vol),div_rms=float(np.sqrt(div2/vol)),div_abs_mean=float(ab/vol),div_max_at_gauss=float(mx));(out/'div_metrics.json').write_text(json.dumps(r,indent=2));print(out,r)
