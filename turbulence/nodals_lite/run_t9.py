#!/usr/bin/env python3
"""Two independent SST jobs (one or two GPUs), then native monolithic CHT."""
import argparse,json,os,sys,subprocess,time,threading
from pathlib import Path
import numpy as np
from mesh_t9 import make
from thermal_t9 import solve,load_flow
ROOT=Path(__file__).resolve().parent

def validate(c):
    if c['arrangement'] not in ('coflow','counterflow'):raise ValueError('arrangement must be coflow or counterflow')
    if c['hot']['inlet_temperature_K']<=c['cold']['inlet_temperature_K']:raise ValueError('hot inlet must be hotter than cold inlet')
    for k in ('inner_diameter_m','length_m','wall_thickness_m','annulus_gap_m','solid_conductivity_W_mK','solid_radial_cells','cold_radial_cells','hot_nr','nz'):
        if c[k]<=0:raise ValueError('positive '+k+' required')
    for name in ('hot','cold'):
        if min(c[name][k] for k in ('Re','nu','density','cp','Pr','Prt'))<=0:raise ValueError('invalid '+name+' properties')
    if c['parallel_flow'] and str(c['hot']['gpu'])==str(c['cold']['gpu']):print('NOTE: both jobs share one GPU; set parallel_flow=false for sequential use',flush=True)

def setup(c,out,meshes):
    template=json.loads(Path(c['flow_template']).read_text());cases=[]
    for name,m in zip(('hot','cold'),meshes):
        p=c[name];D=float(m['diameter']);U=p['Re']*p['nu']/D;k=1.5*(p.get('inlet_intensity',.05)*U)**2;omega=np.sqrt(k)/(.09**.25*p.get('inlet_length_ratio',.07)*D);f=dict(template);f.pop('thermal',None);f.pop('inlet_speed',None);f.pop('flow_model',None);f.update(p.get('flow_overrides',{}));f.update(backend='gpu',mesh=str(out/(name+'.npz')),output=str(out/(name+'_flow')),density=p['density'],nu=p['nu'],inlet_k=k,inlet_tau=1/omega,inlet_omega=omega,turbulence_model='ktau_sst',wall_sampling='centroid',initialization='mesh',restart_checkpoint=None,bf3=True,pipe50_diagnostics=False,a3_channel_audit=False,outer_maxiter=int(c['flow_outer_maxiter']),fixed_iterations=True,fixed_run_outputs=True,live_monitor=False,archive_checkpoints=False,vtu_every=0,force_every=20,report_every=10,checkpoint_every=100)
        for key in ('momentum_rtol','pressure_rtol','scalar_rtol','simple_rtol'):f[key]=p.get('flow_overrides',{}).get(key,c['flow_inner_rtol'])
        if f['scalar_reconstruction']!=template['scalar_reconstruction'] or f.get('scalar_preconditioner','jacobi')!=template.get('scalar_preconditioner','jacobi'):raise ValueError('choose same scalar build variant in common flow template to avoid build race')
        path=out/(name+'.case');path.write_text(json.dumps(f,indent=2));cases.append(path)
    return cases

def env_for(gpu):
    return dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')

def run_flows(c,out,cases):
    # Prebuild serially: imported SST uses a common fixed temporary library path.
    pre='import sys,json;sys.path.insert(0,"wall_sst");from build_support import prepare;from pathlib import Path;p=Path(sys.argv[1]);prepare(json.loads(p.read_text()),p)'
    subprocess.run([sys.executable,'-c',pre,str(cases[0])],cwd=ROOT,env=env_for(c['hot']['gpu']),check=True)
    jobs=[]
    def pump(name,proc,log):
        # Preserve the entire native log; show the usual convergence lines only.
        with log.open('w', buffering=1) as fp:
            for line in proc.stdout:
                fp.write(line)
                stripped=line.strip()
                if (c.get('live_full_log',False) or stripped.startswith(('AMG it=','MOODY it=','OUTPUT ','WALL_SST ','Traceback','RuntimeError','ValueError','FileNotFoundError','INVARIANT WALL SST','A3_INITIAL_NATIVE_STATE')) or 'global_mom=' in stripped or 'Error:' in stripped or 'error:' in stripped.lower()):
                    print(f'[{name.upper()}] {stripped}',flush=True)
        proc.stdout.close()
    def launch(name,path):
        log=out/(name+'_flow.log')
        proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'wall_sst/run_wall_sst.py'),str(path),'--no-monitor'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=ROOT,env=env_for(c[name]['gpu']),text=True,errors='replace',bufsize=1)
        reader=threading.Thread(target=pump,args=(name,proc,log),daemon=True)
        jobs.append((name,proc,reader,log));reader.start()
        print('T9 FLOW',name,'GPU',c[name]['gpu'],'pid',proc.pid,'log',log,flush=True)
    def wait_jobs():
        while True:
            for name,p,_,log in jobs:
                if p.poll() not in (None,0):raise RuntimeError(str(log)+' exit '+str(p.returncode))
            if all(p.poll() is not None for _,p,_,_ in jobs):break
            time.sleep(.2)
    try:
        for name,path in zip(('hot','cold'),cases):
            launch(name,path)
            if not c['parallel_flow']:wait_jobs()
        wait_jobs()
    finally:
        for _,p,_,_ in jobs:
            if p.poll() is None:p.terminate()
        for _,p,reader,_ in jobs:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            reader.join(timeout=5)
    paths=[]
    for name in ('hot','cold'):
        done=[p for p in out.glob(name+'_flow_*') if p.is_dir() and (p/'result.json').is_file() and (p/'checkpoint.npz').is_file()]
        if len(done)!=1:raise RuntimeError('expected exactly one completed '+name+' flow in '+str(out))
        paths.append(done[0])
    return paths

def start_monitor(c,out):
    if not c.get('live_monitor',True):return
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        print('T9 GUI not auto-started: no graphical display; reopen MONITOR_T9.py on desktop.',flush=True);return
    with (out/'monitor.log').open('w') as log:
        subprocess.Popen([sys.executable,'-u',str(ROOT/'MONITOR_T9.py'),'--run',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('T9 GUI started; can reopen with MONITOR_T9.py --run',out,flush=True)

def flow_accept(c,d):
    fr=d['flow_result'];err=float(fr.get('outlet_flux_error_pct',float('inf')));mom=float(fr.get('final_mom_rtol',float('inf')));cont=float(fr.get('final_cont_rtol',float('inf')));return dict(flux_error_pct=err,momentum_residual=mom,continuity_residual=cont,pass_flow=bool(np.isfinite([err,mom,cont]).all() and abs(err)<c['flow_flux_accept_pct'] and mom<c['flow_momentum_accept'] and cont<c['flow_continuity_accept'] and not fr.get('diverged',False)))

def main():
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--thermal-only',help='explicit completed T9 run directory; reuse its saved geometry and flows');a=p.parse_args();c=json.loads(Path(a.case).read_text());validate(c)
    if a.thermal_only:
        old=Path(a.thermal_only).resolve();saved=json.loads((old/'case.json').read_text());flow_paths=[Path(x) for x in json.loads((old/'flow_runs.json').read_text())];meshes=tuple(dict(np.load(old/(k+'.npz'))) for k in ('hot','cold','solid'))
        for key in ('arrangement','inner_diameter_m','length_m','wall_thickness_m','annulus_gap_m','hot_nr','nz','solid_radial_cells','cold_radial_cells'):
            if saved[key]!=c[key]:raise ValueError('thermal-only geometry differs: '+key)
        for name in ('hot','cold'):
            for key in ('Re','nu','density'):
                if saved[name][key]!=c[name][key]:raise ValueError('thermal-only flow properties differ: '+name+'.'+key)
        out=Path(c['output']+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())).resolve();out.mkdir(parents=True)
        for k,m in zip(('hot','cold','solid'),meshes):np.savez(out/(k+'.npz'),**m)
    else:
        out=Path(c['output']+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())).resolve();out.mkdir(parents=True);print('OUTPUT',out,flush=True);meshes=make(c,out);cases=setup(c,out,meshes);(out/'case.json').write_text(json.dumps(c,indent=2));start_monitor(c,out);flow_paths=run_flows(c,out,cases)
    (out/'case.json').write_text(json.dumps(c,indent=2));(out/'flow_runs.json').write_text(json.dumps([str(x) for x in flow_paths],indent=2));
    if a.thermal_only:start_monitor(c,out)
    flows=[load_flow(path,m) for path,m in zip(flow_paths,meshes)];checks={k:flow_accept(c,f) for k,f in zip(('hot','cold'),flows)};print('T9 flow acceptance',checks,flush=True)
    # Separate process sets CUDA visibility before any native library is loaded.
    subprocess.run([sys.executable,'-u',str(ROOT/'run_t9.py'),'--thermal-worker',str(out)],cwd=ROOT,env=env_for(c['thermal_gpu']),check=True)
    d=json.loads((out/'thermal_result.json').read_text());d['flow_acceptance']=checks;d['flow_runs']=[str(x) for x in flow_paths];d['raw_energy_pass']=abs(d['raw_hot_cold_advective_mismatch_pct'])<c.get('raw_energy_accept_pct',3.);d['pass']=bool(d['thermal_pass'] and d['raw_energy_pass'] and all(v['pass_flow'] for v in checks.values()));(out/'result.json').write_text(json.dumps(d,indent=2));print('T9', 'PASS' if d['pass'] else 'REVIEW', 'thermal',d['thermal_pass'],'result',out,flush=True)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--thermal-worker':
        out=Path(sys.argv[2]);c=json.loads((out/'case.json').read_text());m=tuple(dict(np.load(out/(k+'.npz'))) for k in ('hot','cold','solid'));paths=json.loads((out/'flow_runs.json').read_text());f=[load_flow(p,x) for p,x in zip(paths,m)];solve(c,m,f,out)
    else:main()
