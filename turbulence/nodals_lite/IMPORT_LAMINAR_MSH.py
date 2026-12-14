"""Optional importer for an existing straight circular Gmsh tetra mesh."""
import argparse
from pathlib import Path
import numpy as np
from mesh_input import boundary
from run_laminar import facegeo

a=argparse.ArgumentParser();a.add_argument('source');a.add_argument('output');a.add_argument('--axis',nargs=3,type=float,default=[0,0,1]);a.add_argument('--diameter',type=float);c=a.parse_args()
try:import meshio
except ImportError:raise SystemExit('This optional importer requires meshio (python -m pip install meshio). Existing NPZ meshes need no conversion.')
m=meshio.read(c.source);cells=[b.data for b in m.cells if b.type=='tetra']
if not cells:raise ValueError('No linear tetrahedra found; use first-order Gmsh tetra mesh')
E=np.concatenate(cells);ids,E=np.unique(E,return_inverse=True);E=E.reshape(-1,4).astype(np.int32);X=np.asarray(m.points[ids,:3],float)
axis=np.array(c.axis,float);axis/=np.linalg.norm(axis);z=X@axis;L=z.max()-z.min();F,_,_=boundary(E);tol=1e-8*L
inn=np.all(abs(z[F]-z.min())<=tol,axis=1);out=np.all(abs(z[F]-z.max())<=tol,axis=1);wall=~(inn|out)
if not all(np.any(v) for v in (inn,out,wall)):raise ValueError('Cannot find both planar ends; check --axis')
area,_=facegeo(X,F[inn]);ci=np.average(X[F[inn]].mean(1),axis=0,weights=area);delta=X[np.unique(F[wall])]-ci;r=np.linalg.norm(delta-np.outer(delta@axis,axis),axis=1);D=c.diameter if c.diameter is not None else 2*np.median(r)
if np.max(abs(r-D/2))>1e-5*D:raise ValueError('Wall radius inconsistent with straight circular pipe; check axis and diameter')
p=Path(c.output);p.parent.mkdir(parents=True,exist_ok=True);np.savez(p,X=X,E=E,wall_faces=F[wall],inlet_faces=F[inn],outlet_faces=F[out],axis=axis,diameter=D);print(f'{p}: {len(E)} tetrahedra, {len(X)} nodes, D={D:.9g}, L/D={L/D:.8g}')
