#!/usr/bin/env python3
import json, argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
ORIGINAL=Path.home()/'Downloads/NODALS_DD6_BLOCK/results/sudo90_dd6_delaunay_y50_20261209_102858_823419'
CASE=ROOT/'cases/sudo90_s3_full.case'
p=argparse.ArgumentParser();p.add_argument('--original',type=Path,default=ORIGINAL);p.add_argument('--case',type=Path,default=CASE);a=p.parse_args();run=a.original.resolve()
c=json.loads((run/'case.json').read_text());mesh=Path(c['mesh']);mesh=(mesh if mesh.is_absolute() else run.parent.parent/mesh).resolve();potential=run/'potential.npz'
if not potential.is_file():raise SystemExit(f'Missing original iteration-zero potential file: {potential}. Do not substitute the converged checkpoint.')
with np.load(mesh) as m, np.load(potential) as initial:
    assert len(m['E'])==455030 and len(m['X'])==88302 and initial['u'].shape==(88302,3)
    inlet=np.unique(m['inlet_faces']);assert np.array_equal(initial['u'][inlet],m['inlet_velocity'][inlet]),'Saved potential inlet does not match mesh'
    cp=run/'checkpoints/it_000400.npz'
    if cp.exists():
        with np.load(cp) as saved:
            assert np.array_equal(saved['X'],m['X']) and np.array_equal(np.sort(saved['E'],axis=1),np.sort(m['E'],axis=1)),'Mesh identity mismatch'
# Use the exact benchmark-selected fast paths, not the older DD settings.
c.update(backend='gpu',mesh=str(mesh),initialization='potential',potential_initial_file=str(potential),restart_checkpoint=None,graddiv=1.,supg=1.,pspg=1.,vms_cross_stress=0.,vms_residual_stress=0.,bf3=True,bf3_lowrank=True,bf3_precision='full32',scalar_reconstruction='direct',nut_projection='dedicated',wall_profile='split',pressure_cache_p1=True,pressure_cache_p2=True,pressure_cache_audit=False,scalar_execution='split',momentum_mode='coupled',compact_segregated=False,optimized_quadrature=True,fast_interior=2,compact_walls=True,persistent_flow=False,g4b_backend='host',g4c2=False,g4c_schur=False,g4d1=False,schur_approximation='block_A',direct_schur=True,nodal_block_backend='native',host_lean=True,host_parallel=True,host_threads=16,amg_backend='pmis',amg_rebuild_every=10,amg_refresh_fine=False,outer_maxiter=400,simple_maxiter=1,fixed_iterations=True,fixed_run_outputs=True,checkpoint_every=100,archive_checkpoints=True,vtu_every=10,report_every=10,output='results/sudo90_s3_full',live_monitor=False)
if c.get('inlet_speed') is None:c.pop('inlet_speed',None)
a.case.parent.mkdir(parents=True,exist_ok=True);a.case.write_text(json.dumps(c,indent=2)+'\n');print('Prepared',a.case,'\nMesh:',mesh,'\nFresh potential:',potential,'\nPMIS rebuild every 10, no fine refresh. All accepted S3 optimizations enabled.')
