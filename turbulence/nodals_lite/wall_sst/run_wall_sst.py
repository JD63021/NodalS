"""Unified editable-case entry for the invariant adaptive/centroid SST variants."""
import argparse,json,os,sys,subprocess,time,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def resolve(cfg):
    c=dict(cfg)
    c.setdefault('wall_sampling','adaptive' if 'boundaries' in c else 'centroid');c.setdefault('turbulence_model','ktau_sst')
    if 'boundaries' in c:
        first=next((b for b in c['boundaries'].values() if b.get('type')=='velocity_inlet'),None)
        if first is None:raise ValueError('At least one velocity inlet required')
        c.setdefault('inlet_k',float(first['k']))
        c.setdefault('inlet_omega',float(first['omega']))
        c.setdefault('inlet_tau',1./float(first['omega']))
        c.setdefault('adaptive_centroid_guard',True)
        c.setdefault('adaptive_tau_centroid_guard',True)
        if 'inlet_speed' in c:raise ValueError('Use per-patch velocity, not global inlet_speed')
        if c.get('g4c2') or c.get('g4d1'):raise ValueError('Named boundaries initially require standard host reduction')
        c.setdefault('force_every',20)
        c.setdefault('fixed_run_outputs',True)
    if c['turbulence_model']=='sst':c['turbulence_model']='ktau_sst'
    if c['wall_sampling'] not in ('centroid','adaptive'):raise ValueError('wall_sampling must be centroid or adaptive')
    if c['turbulence_model'] not in ('ktau_sst','komega_sst'):raise ValueError('Select ktau_sst or komega_sst')
    # These exact imported kernels implement the invariant formulation only.
    for key,value in [('stabilization_metric','invariant'),('stabilization_model','bazilevs'),('wall_quadrature','symmetric_degree6')]:
        if c.setdefault(key,value)!=value:raise ValueError('Imported wall-SST native variant requires '+key+'='+value+'; legacy choices remain available in the published centroid solver')
    if c.get('backend','gpu')!='gpu':raise ValueError('Integrated wall-SST production path has only been exercised on GPU')
    c.setdefault('backend','gpu');c.setdefault('bf3',True);c.setdefault('bf3_precision','full32');c.setdefault('scalar_reconstruction','direct')
    c.setdefault('scalar_preconditioner','jacobi')
    if not c['bf3'] or c['bf3_precision']!='full32' or c['scalar_reconstruction'] not in ('direct','baseline'):raise ValueError('Imported validated path requires BF3 and full32; scalar_reconstruction=direct or baseline')
    if c.get('wall_profile','fused')!='fused' or c.get('scalar_execution','mixed')!='mixed':raise ValueError('Published split-wall/scalar execution has not yet been ported to this native variant')
    if c.get('restart_checkpoint'):raise ValueError('Fresh start only for this integration; old centroid solver restart remains unchanged')
    for key,value in [('adaptive_spalding_min_yplus',30.),('adaptive_spalding_max_yplus',300.),('adaptive_tau_yplus',300.),('adaptive_ray_max_m',.025),('adaptive_geometry_refresh',100),('adaptive_threads',8)]:c.setdefault(key,value)
    if c['wall_sampling']=='adaptive':
        lo,hi,tgt,dist=[float(c[k]) for k in ('adaptive_spalding_min_yplus','adaptive_spalding_max_yplus','adaptive_tau_yplus','adaptive_ray_max_m')]
        if not all(math.isfinite(x) for x in (lo,hi,tgt,dist)) or not (0<lo<hi and tgt>=lo and dist>0):raise ValueError('Invalid adaptive sampling ranges')
    if c['turbulence_model']=='komega_sst':
        if 'inlet_omega' not in c:c['inlet_omega']=1./c['inlet_tau']
        if 'inlet_tau' not in c:c['inlet_tau']=1./c['inlet_omega']
        if not math.isclose(c['inlet_tau']*c['inlet_omega'],1.,rel_tol=1e-8):raise ValueError('inlet_tau and inlet_omega must be reciprocal; edit them consistently')
    return c

def main():
    p=argparse.ArgumentParser();p.add_argument('case',nargs='?');p.add_argument('--config-stdin',action='store_true');p.add_argument('--no-monitor',action='store_true');a=p.parse_args()
    cfg=resolve(json.load(sys.stdin) if a.config_stdin else json.loads(Path(a.case).read_text()))
    for k in ('mesh','potential_initial_file'):
        if cfg.get(k):cfg[k]=str(Path(cfg[k]).expanduser().resolve())
    prefix=Path(cfg['output']).expanduser().resolve();out=prefix.with_name(prefix.name+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
    out.mkdir(parents=True);cfg['output']=str(out);cfg['output_prefix']=str(prefix)
    casefile=out/'launch.case';casefile.write_text(json.dumps(cfg,indent=2)+'\n');(out/'case.json').write_text(casefile.read_text())
    print('OUTPUT',out,flush=True);print('WALL_SST',json.dumps({k:cfg[k] for k in ('turbulence_model','wall_sampling','adaptive_spalding_min_yplus','adaptive_spalding_max_yplus','adaptive_tau_yplus','adaptive_ray_max_m')}),flush=True)
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
    from build_support import prepare
    prepare(cfg,casefile)
    if cfg.get('live_monitor',True) and not a.no_monitor:
        with (out/'monitor.log').open('w') as log:subprocess.Popen([sys.executable,str(ROOT/'a9_live_monitor.py'),'--run',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    # Process isolation prevents stale native uploaded states when changing wall modes.
    from a7_adaptive import CachedSampler
    import a4_adaptive
    a4_adaptive.AdaptiveSampler=CachedSampler
    if cfg['turbulence_model']=='komega_sst':import run_a9_omega as runner
    else:import run_a4_adaptive as runner
    from a4_scalar_fgs import install
    install(runner.Native,cfg)
    runtime=dict(cfg)
    sys.exit(runner.run(runtime))
if __name__=='__main__':main()
