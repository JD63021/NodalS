#!/usr/bin/env python3
"""One visible GPU; exactly two nonlinear cycles with one SIMPLE each; full32 momentum; S1 in both arms; split wall baseline vs P1/P2 host topology reuse."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
ORIGINAL=Path.home()/'Downloads/NODALS_DD6_BLOCK'
RUN=ORIGINAL/'results/sudo90_dd6_delaunay_y50_20261209_102858_823419'
DEFAULT=ROOT/'cases/sudo90_pressure_p12_bench.case'
def prepare(run,case):
    run=run.resolve();c=json.loads((run/'case.json').read_text());mesh=Path(c['mesh']);mesh=mesh if mesh.is_absolute() else run.parent.parent/mesh
    cp=run/'checkpoints/it_000400.npz'
    if not cp.is_file():raise FileNotFoundError(cp)
    if not mesh.is_file():raise FileNotFoundError(mesh)
    with np.load(cp) as s:
        if int(s['it'])!=400 or len(s['E'])!=455030:raise ValueError('expected the 455030-tet Sudo iteration-400 checkpoint')
        saved=json.loads(str(s['physical_settings']));print('Checkpoint',cp,'physics',saved)
        if any(saved.get(k,0)!=0 for k in ('vms_cross_stress','vms_residual_stress')):raise ValueError('use original no-extra-VMS checkpoint')
    # Native serial SIMPLE uses a global coupled colouring and global PMIS, not DD6 Schwarz.
    c.update(bf3_precision='full32',scalar_reconstruction='direct',nut_projection='dedicated',backend='gpu',mesh=str(mesh.resolve()),restart_checkpoint=str(cp),momentum_mode='coupled',compact_segregated=False,optimized_quadrature=True,fast_interior=2,compact_walls=True,persistent_flow=False,g4b_backend='host',g4c2=False,g4c_schur=False,g4d1=False,schur_approximation='block_A',direct_schur=True,nodal_block_backend='native',host_lean=True,host_parallel=True,host_threads=16,amg_backend='pmis',amg_rebuild_every=10,amg_refresh_fine=False,outer_maxiter=2,simple_maxiter=1,fixed_iterations=True,checkpoint_every=2,archive_checkpoints=True,vtu_every=2,live_monitor=False,report_every=2,output='results/sudo90_pressure_p12_bench')
    if c.get('inlet_speed') is None:c.pop('inlet_speed',None)
    case.parent.mkdir(parents=True,exist_ok=True);case.write_text(json.dumps(c,indent=2)+'\n');print('Prepared editable case:',case)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--audit',action='store_true',help='verify each cached operator against original; timings not representative');ap.add_argument('--run',type=Path,default=RUN);ap.add_argument('--case',type=Path,default=DEFAULT);ap.add_argument('--device',default='0');ap.add_argument('--backend',choices=['gpu','cpu'],default='gpu');a=ap.parse_args();os.chdir(ROOT)
    if a.prepare:prepare(a.run,a.case);return
    if not a.case.exists():prepare(a.run,a.case)
    c=json.loads(a.case.read_text());c['backend']=a.backend; c['nut_projection']='dedicated'
    if a.backend=='cpu':c.update(amg_backend='legacy',direct_schur=True,nodal_block_backend='native',host_threads=2,host_parallel=True,host_lean=True)
    if not(c['bf3'] and c['optimized_quadrature'] is True and c['fast_interior']==2 and c['momentum_mode']=='coupled' and not c.get('compact_segregated') and c['simple_maxiter']==1 and c['outer_maxiter']==2 and c.get('fixed_iterations')):raise ValueError('benchmark requires full coupled BF3, optimized quadrature, fast_interior=2, exactly two cycles with one SIMPLE each')
    if c.get('g4d1',False):raise ValueError('S2 benchmark uses the original non-fused scalar route for matched timings')
    if c.get('vms_cross_stress',0) or c.get('vms_residual_stress',0):raise ValueError('extra VMS terms must be off for both arms')
    out=ROOT/'bench_results'/time.strftime('pressure_p12_%Y%m%d_%H%M%S');out=out.with_name(out.name+'_'+str(os.getpid()));out.mkdir(parents=True)
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=a.device)
    if ',' in a.device:raise ValueError('one GPU only')
    for name,p1,p2 in [('baseline',False,False),('p1',True,False),('p2',False,True),('both',True,True)]:
        arm=c.copy();arm.update(output=str(out/name),bf3_lowrank=True,bf3_precision="full32",scalar_reconstruction="direct",nut_projection="dedicated",wall_profile="split",pressure_cache_p1=p1,pressure_cache_p2=p2,pressure_cache_audit=a.audit,amg_rebuild_every=10,amg_refresh_fine=False);case=out/(name+'.case');case.write_text(json.dumps(arm,indent=2)+'\n');print('RUN',name,'device',a.device,'output',arm['output'],flush=True)
        subprocess.run([sys.executable,'-u','run_general.py',str(case)],env=env,check=True)
    subprocess.run([sys.executable,'POST_PRESSURE_P12.py',str(out)],check=True)
if __name__=='__main__':main()
