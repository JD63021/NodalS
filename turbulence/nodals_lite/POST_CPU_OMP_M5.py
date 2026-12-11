#!/usr/bin/env python3
"""M4 diagnostics plus amortized AMG refresh/reuse timing."""
import argparse, json, statistics
from pathlib import Path
import POST_CPU_OMP_M4 as m4
ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT/'cases/cpu_omp_m5_pipe50_re10m.case'
def main(a):
    cfg=json.loads(a.case.read_text());base=Path(cfg['output']);base=base if base.is_absolute() else ROOT/base
    if a.run:out=a.run.resolve()
    else:
        paths=sorted(base.glob('run_t*/launch.case'),key=lambda p:p.stat().st_mtime)
        if not paths:raise SystemExit('No M5 results yet')
        out=paths[-1].parent
    if not (out/'history.json').exists():raise SystemExit(f'No nonlinear history yet: {out}')
    m4.main(argparse.Namespace(case=a.case,run=out))
    cfg=json.loads((out/'launch.case').read_text());h=json.loads((out/'history.json').read_text())
    events=[];p=out/'amg_events.jsonl'
    if p.exists():
        for line in p.read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:continue # last line can be in flight
    print('\nM5: pressure/scalar rtol',cfg['pressure_rtol'],cfg['scalar_rtol'],'smoother',cfg['amg_smoother'],'interval',cfg['amg_rebuild_every'],'L1 omega',cfg['amg_l1_omega'])
    print('Snapshot refresh calls:',[e['call'] for e in events if e['action']!='reuse'])
    print('Completed AMG event counts:',{k:sum(e['action']==k for e in events if e['call']<=len(h)) for k in ('build','numeric_refresh','reuse')})
    rows={r['it']:r for r in h};timed=[r for r in h if 'production_seconds' in r]
    if not timed:return
    print('All completed cycles: mean production %.6f s; median %.6f s; total %.3f s'%(statistics.mean(r['production_seconds'] for r in timed),statistics.median(r['production_seconds'] for r in timed),sum(r['production_seconds'] for r in timed)))
    for group in ('build','numeric_refresh','reuse'):
        es=[e for e in events if e['action']==group and e['call'] in rows and 'production_seconds' in rows[e['call']]]
        if not es:continue
        rs=[rows[e['call']] for e in es]
        print('%s: n=%d mean cycle=%.6fs median cycle=%.6fs mean AMG event=%.6fs mean PCG=%.2f'%(group,len(es),statistics.mean(r['production_seconds'] for r in rs),statistics.median(r['production_seconds'] for r in rs),statistics.mean(e['seconds'] for e in es),statistics.mean(r['pcg'] for r in rs)))
    print('Pressure PCG mean/max:',statistics.mean(r['pcg'] for r in h),max(r['pcg'] for r in h),'pressure misses:',sum(r.get('pressure_misses',0) for r in h),'scalar misses:',sum(r.get('scalar_misses',0) for r in h))
    print('GPU diagnostic comparison above is a physical comparison, not an equal-linear-tolerance solver benchmark.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',type=Path,nargs='?',default=DEFAULT);p.add_argument('--run',type=Path);main(p.parse_args())
