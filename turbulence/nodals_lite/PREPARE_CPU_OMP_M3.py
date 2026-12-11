#!/usr/bin/env python3
"""Reuse the M1 channel mesh generator; export the production NPZ schema."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from audit_cpu_omp_m1 import mesh
from mesh_input import boundary

def main(a):
 X,cells=mesh(a.nx,a.ny,a.nz,a.grading);E=np.ascontiguousarray(cells[:,:4]);F,owner,opp=boundary(E)
 fi=np.all(X[F,0]==0.,axis=1);fo=np.all(X[F,0]==4.,axis=1);fw=~(fi|fo)
 if not np.all((cells[owner[fw],4]&(1<<opp[fw]))!=0):raise RuntimeError('wall tag mismatch')
 if not np.all((cells[owner[fi|fo],4]&(1<<opp[fi|fo]))==0):raise RuntimeError('inlet/outlet marked wall')
 # Uniform axial inlet, tangential to all four side walls. Re based on hydraulic D=1.
 U=np.zeros((len(X),3));U[:,0]=1.;bc=np.zeros_like(U);bc[X[:,0]==0]=U[X[:,0]==0]
 target=ROOT/'meshes/cpu_omp_m3_channel.npz';target.parent.mkdir(exist_ok=True)
 case=ROOT/'cases/cpu_omp_m3_channel.case';case.parent.mkdir(exist_ok=True)
 if (target.exists() or case.exists()) and not a.force:
  if target.exists() and case.exists():print('Existing mesh and editable case retained. Use --force only to regenerate.');return
  raise SystemExit('Partial existing preparation; use --force to regenerate')
 np.savez(target,X=X,E=E,wall_faces=F[fw],inlet_faces=F[fi],outlet_faces=F[fo],initial_velocity=U,inlet_velocity=bc,inlet_direction=np.array([1.,0.,0.]))
 cfg=dict(mesh=str(target),output=str(ROOT/'results/cpu_omp_m3_channel'),backend='cpu',cpu_threads=32,
  nu=1e-5,inlet_k=.00375,inlet_tau=.07/(.09**.75*np.sqrt(.00375))*.09,
  outer_maxiter=60,fixed_iterations=True,fixed_run_outputs=True,outer_rtol=.001,global_rtol=None,
  relaxation=.5,flow_relaxation=.5,graddiv=1.,supg=1.,pspg=1.,bf3=True,bf3_precision='full32',
  stabilization_metric='invariant',stabilization_model='bazilevs',wall_quadrature='symmetric_degree6',
  optimized_quadrature=True,fast_interior=2,scalar_reconstruction='direct',wall_profile='split',
  scalar_execution='split',nut_projection='dedicated',packed_wall_distance=True,host_lean=True,host_parallel=True,
  momentum_mode='coupled',compact_segregated=False,persistent_flow=False,compact_walls=True,
  simple_maxiter=1,simple_normalization='local',simple_rtol=.01,momentum_sweeps=2,momentum_damping=.9,
  pressure_relaxation=.7,pressure_rtol=.001,pressure_maxiter=150,scalar_rtol=.001,scalar_maxiter=150,
  schur_approximation='block_A',direct_schur=True,nodal_block_backend='native',amg_backend='legacy',amg_refresh='cached',
  pressure_cache_p1=True,pressure_cache_p2=True,g4b_backend='host',g4c_schur=False,g4c2=False,g4d1=False,
  report_every=5,checkpoint_every=10,archive_checkpoints=True,vtu_every=0)
 case.write_text(json.dumps(cfg,indent=2)+'\n');print(f'{target}: {len(E)} tets, {len(X)} nodes, {sum(fw)} wall triangles; {case}')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--nx',type=int,default=24);p.add_argument('--ny',type=int,default=12);p.add_argument('--nz',type=int,default=12);p.add_argument('--grading',type=float,default=1.2);p.add_argument('--force',action='store_true');a=p.parse_args()
 if min(a.nx,a.ny,a.nz)<2 or a.grading<1:p.error('invalid dimensions or grading')
 main(a)
