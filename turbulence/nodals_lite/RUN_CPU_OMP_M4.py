#!/usr/bin/env python3
"""Run the already validated M3 OpenMP libraries on the exact GPU pipe mesh."""
import argparse, datetime, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT/'cases/cpu_omp_m4_pipe50_re10m.case'
LIB=ROOT/'build/cpu_omp_m3/omp'

def worker(case):
    import ctypes as ct
    import numpy as np
    from run_sudo_s3_production import run
    cfg=json.loads(case.read_text());threads=int(cfg['cpu_threads'])
    simple=ct.CDLL(str(LIB/'libsimple_cpu.so'));rans=ct.CDLL(str(LIB/'librans_full32_wall_split_cpu.so'))
    if simple.simple_is_cuda() or rans.rans_is_cuda():raise RuntimeError('Expected CPU libraries')
    simple.nodals_m2_set_threads.argtypes=[ct.c_int];simple.nodals_m2_set_threads.restype=ct.c_int
    actual=simple.nodals_m2_set_threads(threads)
    if actual!=threads:raise RuntimeError(f'Requested {threads}, got {actual} OpenMP threads')
    print('M4 CPU threads:',actual,'legacy AMG refresh:',cfg.get('amg_refresh'),flush=True)
    rc=run(cfg)
    # A non-fixed run can legitimately hit its outer cap (runner returns 3).
    if rc not in (0,3):raise SystemExit(rc)
    out=Path(cfg['output']);r=json.loads((out/'result.json').read_text())
    with np.load(out/'checkpoint.npz') as cp:
        fields=('u','p','k','tau','nut')
        if not all(np.all(np.isfinite(cp[k])) for k in fields) or np.any(cp['k']<=0) or np.any(cp['tau']<=0) or np.any(cp['nut']<0):raise RuntimeError('Invalid final fields')
        if int(cp['it'])!=r['steps']+r.get('source_iteration',0):raise RuntimeError('Checkpoint iteration mismatch')
    if cfg.get('fixed_iterations') and r['steps']!=cfg['outer_maxiter']:raise RuntimeError('Incomplete fixed-iteration run')
    (out/'m4_completed.json').write_text(json.dumps(dict(completed=True,threads=actual,steps=r['steps'],converged=r.get('converged'),runner_return=rc),indent=2))
    print('M4 run completed (physical accuracy to be assessed):',out,flush=True)

def main(a):
    cfg=json.loads(a.case.read_text());threads=a.threads if a.threads is not None else int(cfg['cpu_threads'])
    if threads<1 or threads>256:raise SystemExit('cpu_threads must be 1..256')
    if a.steps is not None:
        if a.steps<1:raise SystemExit('--steps must be positive')
        cfg['outer_maxiter']=a.steps;cfg['fixed_iterations']=True
    for f in ('libsimple_cpu.so','librans_full32_wall_split_cpu.so','libdistance.so','libhostcsr.so'):
        if not (LIB/f).is_file():raise SystemExit(f'Missing {LIB/f}; build M3 first')
    required={'backend':'cpu','bf3_precision':'full32','scalar_reconstruction':'direct','wall_profile':'split','amg_backend':'legacy'}
    for k,v in required.items():
        if cfg.get(k)!=v:raise SystemExit(f'M3 library compatibility: {k} must be {v!r}')
    root=Path(cfg['output']).expanduser();root=root if root.is_absolute() else ROOT/root
    out=root/('run_t%03d_'%threads+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    cfg.update(cpu_threads=threads,host_threads=threads,wall_threads=threads,output=str(out));launch=out/'launch.case';launch.write_text(json.dumps(cfg,indent=2)+'\n')
    env=dict(os.environ,NODALS_CPU_OMP_LIBDIR=str(LIB),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1');env.setdefault('OMP_PLACES','cores');env.setdefault('OMP_PROC_BIND','close');env.setdefault('OMP_SCHEDULE','static')
    print('M4 result directory:',out,flush=True)
    subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),str(launch),'--worker'],cwd=ROOT,env=env,check=True)
    subprocess.run([sys.executable,str(ROOT/'POST_CPU_OMP_M4.py'),str(a.case),'--run',str(out)],cwd=ROOT,check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',type=Path,nargs='?',default=DEFAULT);p.add_argument('--threads',type=int);p.add_argument('--steps',type=int);p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.worker:worker(a.case)
    else:main(a)
