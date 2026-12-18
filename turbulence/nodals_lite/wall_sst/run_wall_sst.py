"""Unified editable-case entry for the invariant adaptive/centroid SST variants."""
import argparse,json,os,sys,subprocess,time,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def resolve(cfg):
    c=dict(cfg)
    c.setdefault('wall_sampling','centroid');c.setdefault('turbulence_model','ktau_sst')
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
    wp=c.setdefault('wall_profile','fused');se=c.setdefault('scalar_execution','mixed')
    if wp not in ('fused','split') or se not in ('mixed','split'):raise ValueError('Invalid execution mode')
    perf=wp=='split' or se=='split' or c.get('pressure_cache_p1') or c.get('pressure_cache_p2')
    if perf:
        if c['turbulence_model']!='ktau_sst' or c['wall_sampling']!='centroid':raise ValueError('PERF1 initially supports invariant k-tau centroid only')
        if c['scalar_reconstruction']!='direct' or c.get('optimized_quadrature') is not True or int(c.get('fast_interior',0))<2 or c.get('compact_segregated',False) or c.get('momentum_mode')!='coupled' or c.get('g4b_backend','host')!='host' or c.get('g4c2') or c.get('g4c_schur') or c.get('g4d1') or not c.get('host_parallel',True):raise ValueError('PERF1 requires existing optimized full coupled host path; no silent fallback')
        if wp=='split' and c.get('persistent_flow',False) and not c.get('perf4_mode',0):raise ValueError('PERF1 split wall tested only with nonpersistent flow')
    cm=c.setdefault('perf3_cache_mode',0)
    if cm not in (0,1,2):raise ValueError('PERF3 cache mode must be 0/1/2')
    if cm:
        if not (wp=='split' and se=='split' and c.get('pressure_cache_p1') and c.get('pressure_cache_p2') and c.get('nut_projection')=='dedicated' and (not c.get('persistent_flow',False) or c.get('perf4_mode',0))):raise ValueError('PERF3 requires validated PERF1 D_all with dedicated nut')
    p4=c.setdefault('perf4_mode',0)
    if p4 not in (0,1,2,3,4):raise ValueError('PERF4 mode must be 0..4')
    if p4 and not (cm==2 and c.get('persistent_flow') and c.get('amg_backend')=='pmis' and c.get('host_lean',True) and c.get('direct_schur') and c.get('nodal_block_backend')=='native' and c.get('schur_approximation')=='block_A' and c.get('scalar_preconditioner','jacobi')==('none' if c.get('scalar_solver')=='fgs-fixed' else 'jacobi')):raise ValueError('PERF4 requires validated full coupled PERF3 with PMIS and Jacobi BiCGStab')
    if c.get('scalar_solver')=='fgs-fixed':
        if not (c.get('perf5_mode')==2 and c.get('perf6_schedule') and c.get('k_sweeps')==c.get('tau_sweeps')==2 and c.get('momentum_sweeps')==2 and c.get('pressure_rtol')==0.1):
            raise ValueError('Expected PERF7 resident 2/2/2 and pressure 0.1')
    p5=c.setdefault('perf5_mode',0)
    if p5 not in (0,1,2):raise ValueError('PERF5 mode must be 0,1,2')
    if p5 and not (p4==4 and c.get('backend')=='gpu' and c.get('wall_sampling')=='centroid' and c.get('turbulence_model')=='ktau_sst' and c.get('momentum_mode')=='coupled' and c.get('fixed_iterations') and c.get('fixed_run_outputs') and c.get('pipe50_diagnostics') and not c.get('vtu_every',0) and c.get('simple_maxiter')==1 and c.get('outer_maxiter',0)>=4 and c.get('report_every',0)>0):raise ValueError('PERF5 restricted to fixed-iteration validated coupled centroid Re10M pipe with PERF4 E; no VTU during this experiment')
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
