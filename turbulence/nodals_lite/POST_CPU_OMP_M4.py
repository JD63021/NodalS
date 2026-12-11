#!/usr/bin/env python3
"""Latest pipe history, quarter errors, timing and same-iteration GPU reference."""
import argparse,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT/'cases/cpu_omp_m4_pipe50_re10m.case'
def load(p):return json.loads(p.read_text())
def val(r,k):return float(r.get(k,float('nan')))
def med(r):
    t=[v['seconds'] for v in r.get('cycle_timings',[])];return statistics.median(t[min(5,len(t)-1):]) if t else float('nan')
def line(r):
    return f"{r['it']:5d} {val(r,'wall_friction_error_pct'):+9.3f} {val(r,'whole_moody_pct'):+9.3f} {val(r,'developed_moody_pct'):+9.3f} {val(r,'yp'):8.2f} {val(r,'outlet_flux_error_pct'):+10.3e} {val(r,'nonlinear_mom_abs'):10.3e} {val(r,'nonlinear_cont_abs'):10.3e} {r.get('pcg',0):4d} {r.get('k_iterations',0):3d}/{r.get('tau_iterations',0):3d} {val(r,'production_seconds'):9.4f}"
def quarters(r):
    for k,label in [('quarter_wall_moody_pct','wall'),('quarter_moody_pct','pressure')]:
        x=r.get(k,[])
        if len(x)==4:print(f"  it={r['it']:4d} {label:8s}: "+' '.join(f'{v:+9.3f}%' for v in x))
def main(a):
    cfg=load(a.case);base=Path(cfg['output']);base=base if base.is_absolute() else ROOT/base
    runs=sorted(base.glob('run_t*/m4_completed.json'),key=lambda p:p.stat().st_mtime)
    if a.run:out=a.run.resolve()
    elif runs:out=runs[-1].parent
    else:
        histories=sorted(base.glob('run_t*/history.json'),key=lambda p:p.stat().st_mtime)
        if not histories:raise SystemExit('No pipe results yet')
        out=histories[-1].parent
    cc=load(out/'launch.case');h=load(out/'history.json');d=[r for r in h if 'dp' in r];print(out)
    print('Threads:',cc['cpu_threads'],'nu:',cc['nu'],'graddiv:',cc['graddiv'],'SUPG:',cc['supg'],'PSPG:',cc['pspg'],'AMG:',cc['amg_backend'],cc['amg_refresh']);print('Formulation:',{k:cc.get(k) for k in ('stabilization_metric','stabilization_model','wall_quadrature')})
    print(' it    wall err% whole dP%   slope%       y+      flux%       mom abs   cont abs    PCG   k/tau     cycle s')
    for r in d:
        if r['it']==1 or r['it']%10==0 or r is d[-1]:print(line(r))
    print('Four 12.5D quarters (Moody error %):')
    for r in d:
        if r['it']%100==0 or r is d[-1]:quarters(r)
    if not (out/'result.json').exists():print('Run in progress or incomplete; final timing/validation not yet available.');return
    r=load(out/'result.json');last=d[-1];cycles=r.get('cycle_timings',[]);warm=cycles[min(5,len(cycles)-1):] if cycles else []
    print(f"Final Re={val(r,'Re'):.9g}, dP={val(r,'dp'):.9g}, f_wall={val(r,'f_wall'):.9g}, f_pressure={val(r,'f_pressure'):.9g}, Moody={val(r,'moody'):.9g}")
    print(f"Median production {med(r):.6f} s; loop {r['loop_seconds']:.3f} s; host peak RSS {val(r,'host_peak_rss_kib')/1048576:.3f} GiB; AMG levels {r.get('amg_levels')}; pressure/scalar misses {r.get('pressure_misses')}/{r.get('scalar_misses')}")
    keys=('flow_assembly','flow_native_kernel','schur_and_bc_setup','amg_host_setup','amg_numeric_native','simple_native_total','simple_iterations','scalar_assembly','k_kernel','tau_kernel','scalar_solve','nut_projection','nut_kernel')
    print('Median phase timings, seconds (nested phases overlap; do not sum):')
    for k in keys:
        v=[x.get('timing',{}).get(k,0.) for x in warm]
        if v and any(v):print(f'  {k:26s} {statistics.median(v):.6f}')
    ref=Path(cc.get('m4_reference_dir','/nonexistent'));rh=ref/'history.json';refrow=None
    eligible=not cc.get('restart_checkpoint') and all(cc.get(k)==v for k,v in cc.get('m4_reference_physics',{}).items())
    if not eligible:print('Physical/formulation settings or initialization changed; skipping same-iteration GPU comparison.')
    if eligible and rh.is_file():
        refrow=next((x for x in load(rh) if x.get('it')==last['it'] and 'dp' in x),None)
    if eligible and refrow is None and last['it']==400:
        refrow=cc.get('m4_reference_recorded');print('Using previously recorded GPU checkpoint-400 reference (history not available at matching iteration).')
    if refrow:
        print('GPU reference vs CPU at same outer iteration:')
        for k in ('wall_friction_error_pct','whole_moody_pct','developed_moody_pct','dp','yp','outlet_flux_error_pct'):
            if k in refrow and k in last:print(f'  {k:26s} GPU {refrow[k]:+.8g} CPU {last[k]:+.8g} difference {last[k]-refrow[k]:+.5g}')
        if 'production_seconds' in refrow:print('GPU production seconds at this iteration:',refrow['production_seconds'])
    else:print('No same-iteration GPU diagnostic reference found; no CPU/GPU parity claim.')
    print('Completed runs (compare equal case settings and iteration counts):')
    for p in runs:
        q=p.parent/'result.json'
        if not q.is_file():continue
        z=load(q);lc=load(p.parent/'launch.case');print(f"  {p.parent.name} threads={lc['cpu_threads']:3d} cycles={z['steps']:4d} median={med(z):.6f}s wall={val(z,'wall_friction_error_pct'):+.3f}% slope={val(z,'developed_moody_pct'):+.3f}%")
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',type=Path,nargs='?',default=DEFAULT);p.add_argument('--run',type=Path);main(p.parse_args())
