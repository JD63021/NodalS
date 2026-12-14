import argparse,json,pathlib

def latest(case):
    cfg=json.loads(pathlib.Path(case).read_text());p=pathlib.Path(cfg['output']);runs=sorted([x for x in p.parent.glob(p.name+'_*') if (x/'history.json').exists()],key=lambda x:x.stat().st_mtime)
    if not runs:raise FileNotFoundError('No saved laminar history yet')
    return runs[-1]

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case',nargs='?',default='cases/laminar_pipe50.case');c=a.parse_args();p=latest(c.case);print('Run:',p)
    h=json.loads((p/'history.json').read_text());print(' it    dP Pa         whole%     slope%    profileL2%    flux%      mom        cont       PCG  sec')
    for r in h:
        if 'dp_Pa' in r:print(f'{r["it"]:4d} {r["dp_Pa"]:13.7g} {r["dp_error_pct"]:+9.3f} {r["slope_error_pct"]:+9.3f} {r["profile_L2_pct"]:11.3f} {r["flux_error_pct"]:+10.3e} {r["nonlinear_mom"]:10.3e} {r["nonlinear_cont"]:10.3e} {r["pcg"]:4d} {r["cycle_s"]:.3f}')
    if (p/'result.json').exists():
        d=json.loads((p/'result.json').read_text());print('\nFinal:');print(json.dumps({k:v for k,v in d.items() if not isinstance(v,list)},indent=2))

    # Also works on interrupted runs, using the latest saved history.
    warm=[r for r in h if r['it']>10][-30:]
    if warm:
        from statistics import mean, median
        print(f"\nTiming window: iterations {warm[0]['it']}–{warm[-1]['it']}, {len(warm)} cycles")
        print(f"Cycle mean {mean(r['cycle_s'] for r in warm):.4f} s; median {median(r['cycle_s'] for r in warm):.4f} s")
        keys=list(warm[-1].get('timing_s',{}))
        if keys:
            print('Native timing groups (overlapping; do not sum):')
            for key in keys: print(f"  {key:24s} {1000*mean(r.get('timing_s',{}).get(key,0.) for r in warm):9.3f} ms")
        if warm[-1].get('cache_counters'): print('Pressure cache:',warm[-1]['cache_counters'])
    saved=json.loads((p/'case.json').read_text())
    keys=('optimized_quadrature','fast_interior','pressure_cache_p1','pressure_cache_p2','momentum_sweeps','momentum_damping','pressure_relaxation','flow_relaxation','pressure_rtol')
    print('Saved case controls:',{k:saved.get(k) for k in keys})
    if (p/'assembly_audit.json').exists(): print('P1 moment parity:',json.loads((p/'assembly_audit.json').read_text()))
