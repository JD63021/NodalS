#!/usr/bin/env python3
import json, sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
case=Path(sys.argv[1]) if len(sys.argv)>1 else root/'cases/cpu_omp_m3_channel.case'
cfg=json.loads(case.read_text());base=Path(cfg['output']);base=base if base.is_absolute() else root/base
runs=sorted(base.glob('run_*/summary.json'))
if not runs:raise SystemExit('No completed comparison summary yet')
p=runs[-1];r=json.loads(p.read_text());print(p);print('Numerical parity:',r['numerical_pass'])
for name,v in r['runs'].items():
 print(f"{name}: {v['threads']} threads, {v['steps']} cycles, median production {v['median_production_s']:.6f}s, dP={v['dp']:.8g}, y+={v['yplus']:.4g}, flux error={v['flux_error_pct']:+.5g}%, pressure/scalar misses={v['pressure_misses']}/{v['scalar_misses']}")
 print('Final residuals',v['final_mom'],v['final_cont'],'AMG',v['amg_levels'])
 print('it    dP        flux%      mom         cont         PCG   k/tau    cycle_s')
 h=json.loads((p.parent/name/'history.json').read_text())
 for row in h:
  if 'dp' in row:print(f"{row['it']:4d} {row['dp']:+.7g} {row['outlet_flux_error_pct']:+.4g} {row['nonlinear_mom']:.3e} {row['nonlinear_cont']:.3e} {row['pcg']:4d} {row['k_iterations']}/{row['tau_iterations']} {row.get('production_seconds',float('nan')):.5f}")
if 'production_speedup' in r:print('Median production speedup:',r['production_speedup'])
for group in ('frozen_checks','final_field_checks'):
 for k,v in r.get(group,{}).items():print(group,k,'rel',v['relative_l2'],'max',v['max_abs'],'PASS' if v['pass_'] else 'FAIL')
