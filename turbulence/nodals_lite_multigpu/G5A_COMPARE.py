#!/usr/bin/env python3
"""Run matched two-cycle G4D1 block/warp assembly benchmarks and compare final checkpoints."""
import argparse,json,os,pathlib,subprocess,sys,numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cpu','gpu'],default='gpu');p.add_argument('--rings',nargs='+',type=int,default=[2,4]);p.add_argument('--audit',action='store_true',help='audit the same frozen scalar operator and true residual (timings contaminated)');p.add_argument('--threads',type=int,default=16);p.add_argument('--variant',choices=['native','flow'],default='flow');p.add_argument('--scalar-rtol',type=float,default=0.1);p.add_argument('--scalar-maxiter',type=int,default=150);a=p.parse_args()
base=[sys.executable,'SCALE.py','--backend',a.backend,'--mode','segregated','--rings',*map(str,a.rings),'--cycles','2','--amg-backend','pmis' if a.backend=='gpu' else 'legacy','--direct-schur','--smoother','jacobi','--momentum-sweeps','4','--momentum-moments','--compact-walls','--compact-segregated','--wall-threads',str(a.threads),'--host-threads',str(a.threads)]
runs=[]
for method in ('reference','warp'):
    cmd=base+['--nodal-block-backend','native','--g4b-backend',a.variant]+['--g4c-schur','--g4c2','--scalar-rtol',str(a.scalar_rtol),'--scalar-maxiter',str(a.scalar_maxiter)]+['--g4d1']+(['--warp-moments'] if method=='warp' else [])+(['--audit-g4d1','--audit-g4c'] if a.audit else [])
    print('RUN',method,flush=True)
    q=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);print(q.stdout,flush=True)
    if q.returncode:
        print('SCALE failed; inspect the latest scaling directory log',file=sys.stderr);sys.exit(q.returncode)
    runs.append(ROOT/q.stdout.strip().split('Benchmark directory:')[-1].strip())
print('Reference:',runs[0]);print('G5A:',runs[1]);print('Comparison tolerances: pressure 1e-6; other fields 1e-8; counts identical (FP32 AMG / FP64 fields).');print('Audit enabled:',a.audit,'(timings include audits)' if a.audit else '')
fail=False
for p0 in sorted(runs[0].glob('*/result.json')):
    p1=runs[1]/p0.relative_to(runs[0]);d0=json.loads(p0.read_text());d1=json.loads(p1.read_text())
    with np.load(p0.parent/'checkpoint.npz') as c0,np.load(p1.parent/'checkpoint.npz') as c1:
        assert np.array_equal(c0['X'],c1['X']) and np.array_equal(c0['E'],c1['E'])
        err={k:float(np.linalg.norm(c1[k]-c0[k])/max(np.linalg.norm(c0[k]),1e-30)) for k in ('u','p','k','tau','nut')}
    print('tets',d0['tets'],'field relative L2',err)
    print('  pressure/scalar misses',[(d['pressure_misses'],d['scalar_misses']) for d in (d0,d1)],'PCG',d0['total_pcg'],d1['total_pcg'])
    print('  wall mean',d0['max_face_mean'],d1['max_face_mean'],'dP',d0['dp'],d1['dp'])
    print('  peak tracked MB',d0['peak_native_buffer_bytes']/1e6,d1['peak_native_buffer_bytes']/1e6,'host RSS MB',d0['host_peak_rss_kib']*1024/1e6,d1['host_peak_rss_kib']*1024/1e6)
    for c0,c1 in zip(d0['cycle_timings'],d1['cycle_timings']):
        t0,t1=c0['timing'],c1['timing'];print('  cycle',c0['step'],'RANS s',round(c0['seconds'],6),round(c1['seconds'],6),'nodal stage s',round(t0['host_nodal_blocks'],6),round(t1['host_nodal_blocks'],6),'G5A', {k:[round(t0.get(k,0),6),round(t1.get(k,0),6)] for k in ('flow_native_kernel','g5_bulk_kernel','g5_wall_kernel','g5_bulk_cells','g5_wall_cells')})
        print('    phase seconds (reference/G5A):',{k:[round(t0.get(k,0),6),round(t1.get(k,0),6)] for k in ('flow_assembly','scalar_assembly','scalar_solve','host_scalar_bc','nut_projection')})
    counts=('total_simple','total_pcg','pressure_misses','scalar_misses','negative_candidates');same=all(d0[k]==d1[k] for k in counts)
    histories=[json.loads((p.parent/'history.json').read_text()) for p in (p0,p1)];same=same and all(x[k]==y[k] for x,y in zip(*histories) for k in ('tau_limited','negative_k','negative_tau','k_iterations','tau_iterations'))
    print('  scalar iteration histories:',[[(h['it'],h['k_iterations'],h['tau_iterations'],h['k_true_rtol'],h['tau_true_rtol']) for h in hs] for hs in histories])
    ok=all(np.isfinite(v) and v<(1e-6 if k=='p' else 1e-8) for k,v in err.items()) and same
    print('  FIELD/COUNT PARITY', 'PASS' if ok else 'REVIEW (inspect iteration histories; no silent pass)');fail|=not ok
if a.audit:
    for log in sorted(runs[1].glob('*.log')):
        for line in log.read_text().splitlines():
            if line.startswith(('G4C_SCHUR_INVERSE_AUDIT','G4C_PMIS_REFRESH_AUDIT','G4D1_SCALAR_AUDIT')):print(log.name,line)
print('POST_SCALE reference:',runs[0]);print('POST_SCALE G5A:',runs[1]);sys.exit(1 if fail else 0)
