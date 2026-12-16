#!/usr/bin/env python3
"""Prepare a fresh SST run using the integrated production case as template."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--mesh',default='meshes/laminar_pipe50_sym_69k.npz');p.add_argument('--template',default='cases/ahmed25_613k_adaptive.case');p.add_argument('--Re',type=float,default=44001.);p.add_argument('--nu',type=float,default=1.460735e-5);p.add_argument('--power',type=float,default=7.);p.add_argument('--intensity',type=float,default=.05);p.add_argument('--length-ratio',type=float,default=.07);a=p.parse_args()
with np.load(a.mesh) as f:m={k:f[k] for k in f.files}
X=m['X'];I=m['inlet_faces'];D=float(m['diameter']);axis=m['axis']/np.linalg.norm(m['axis']);s=m['section_s'];assert abs((s[-1]-s[0])/D-50)<.01,'expected 50D pipe'
area=np.linalg.norm(np.cross(X[I[:,1]]-X[I[:,0]],X[I[:,2]]-X[I[:,0]]),axis=1)/2
center=np.average(X[I].mean(1),axis=0,weights=area);dx=X-center;r=np.linalg.norm(dx-np.outer(dx@axis,axis),axis=1)
U=a.Re*a.nu/D;v=np.maximum(1-2*r/D,.035)**(1/a.power);v*=U*area.sum()/np.sum(area*v[I].mean(1));m['initial_velocity']=v[:,None]*axis;m['inlet_velocity']=np.zeros_like(X);nodes=np.unique(I);m['inlet_velocity'][nodes]=m['initial_velocity'][nodes];m['inlet_direction']=axis
mesh=Path('meshes/t3_pipe50_sst.npz');mesh.parent.mkdir(exist_ok=True);np.savez(mesh,**m)
c=json.loads(Path(a.template).read_text());c.pop('inlet_speed',None);c.pop('flow_model',None);c.pop('Re',None)
k=1.5*(a.intensity*U)**2;omega=np.sqrt(k)/(.09**.25*a.length_ratio*D)
c.update(mesh=str(mesh),output='results/t3_pipe50_sst',nu=a.nu,density=1.,inlet_k=k,inlet_omega=omega,inlet_tau=1/omega,wall_sampling='centroid',turbulence_model='komega_sst',initialization='mesh',restart_checkpoint=None,pipe50_diagnostics=True,a3_channel_audit=False,fixed_iterations=True,fixed_run_outputs=True,outer_maxiter=500,checkpoint_every=100,report_every=10,live_monitor=False,archive_checkpoints=True,force_every=0,vtu_every=100)
# Force diagnostic may use modulo force_every; use positive value.
c['force_every']=20
Path('cases/t3_pipe50_sst.case').write_text(json.dumps(c,indent=2)+'\n');print('Prepared',mesh,'and cases/t3_pipe50_sst.case; Re',a.Re,'Ub',U,'k',k,'omega',omega,'tets',len(m['E']))
