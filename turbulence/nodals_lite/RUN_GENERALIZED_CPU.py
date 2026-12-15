#!/usr/bin/env python3
"""Launch the isolated generalized OpenMP solver with editable cases."""
import argparse, ctypes as ct, datetime, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LIB=ROOT/'build/generalized_cpu'
DEFAULT=ROOT/'cases/generalized_cpu_pipe50_re10000_nr4_nz64.case'

def worker(path):
    import native
    from cpu_amg_m5 import periodic_cached_amg
    cfg=json.loads(path.read_text());threads=int(cfg['cpu_threads'])
    if cfg.get('flow_model')=='laminar':from RUN_GENERALIZED_CPU_LAMINAR import run
    else:from RUN_GENERALIZED_CPU_FLOW import run
    lib=ct.CDLL(str(LIB/'libsimple_cpu.so'))
    lib.nodals_m2_set_threads.argtypes=[ct.c_int];lib.nodals_m2_set_threads.restype=ct.c_int
    if lib.simple_is_cuda() or lib.nodals_m2_set_threads(threads)!=threads:raise RuntimeError('CPU thread setup failed')
    native.CachedAMG=periodic_cached_amg(native.CachedAMG,cfg,Path(cfg['output'])/'amg_events.jsonl')
    sys.exit(run(cfg))

def main():
    p=argparse.ArgumentParser();p.add_argument('case',type=Path,nargs='?',default=DEFAULT)
    p.add_argument('--threads',type=int);p.add_argument('--worker',action='store_true');p.add_argument('--no-monitor',action='store_true');a=p.parse_args()
    if a.worker:worker(a.case)
    cfg=json.loads(a.case.read_text());threads=a.threads if a.threads is not None else int(cfg['cpu_threads'])
    if not 1<=threads<=256:raise ValueError('cpu_threads must be 1..256')
    if not cfg.get('boundaries'):raise ValueError('Named boundaries required')
    required={'backend':'cpu','amg_backend':'legacy','amg_refresh':'cached'}
    if cfg.get('flow_model')!='laminar':required.update(bf3_precision='full32',wall_profile='split',scalar_reconstruction='direct',scalar_execution='split')
    for name,value in required.items():
        if cfg.get(name)!=value:raise ValueError(f'{name} must be {value!r}')
    for f in ('libsimple_cpu.so','librans_full32_wall_split_cpu.so','libdistance.so','libhostcsr.so'):
        if not (LIB/f).is_file():raise SystemExit('Missing '+str(LIB/f)+'; run BUILD_GENERALIZED_CPU.sh')
    cfg['mesh']=str((ROOT/Path(cfg['mesh']).expanduser()).resolve())
    prefix=(ROOT/Path(cfg['output']).expanduser()).resolve();out=prefix.with_name(prefix.name+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    cfg.update(cpu_threads=threads,host_threads=threads,wall_threads=threads,output=str(out));launch=out/'launch.case';launch.write_text(json.dumps(cfg,indent=2)+'\n');(out/'case.json').write_text(launch.read_text())
    env=dict(os.environ,NODALS_CPU_OMP_LIBDIR=str(LIB),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    env.setdefault('OMP_PLACES','cores');env.setdefault('OMP_PROC_BIND','close');env.setdefault('OMP_SCHEDULE','static')
    print('OUTPUT',out,flush=True)
    if cfg.get('live_monitor',True) and not a.no_monitor:
        with (out/'monitor.log').open('w') as log:
            subprocess.Popen([sys.executable,str(ROOT/'generalized_cpu/a9_live_monitor.py'),'--run',str(out)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=env,start_new_session=True)
    rc=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),str(launch),'--worker'],cwd=ROOT,env=env).returncode
    if rc not in (0,3):raise SystemExit(rc)
    if not (out/'result.json').exists():raise RuntimeError('Missing nonlinear result')
    print('Completed:',out,'converged:',json.loads((out/'result.json').read_text())['converged'],flush=True)
    if cfg.get('pipe50_diagnostics',False) and cfg.get('flow_model')!='laminar':
        subprocess.run([sys.executable,str(ROOT/'POST_GENERALIZED_CPU_PIPE.py'),'--run',str(out)],cwd=ROOT,check=True)
    sys.exit(rc)

if __name__=='__main__':main()
