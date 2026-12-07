#!/usr/bin/env python3
"""H4.4g CPU-only native assembly / Python monolithic PCD research driver."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys, subprocess, pathlib, json, configparser, datetime, time, runpy, contextlib, io, hashlib
root=pathlib.Path(__file__).resolve().parent;os.chdir(root)
case=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'cases/H447_50D_COARSE.case');c=configparser.ConfigParser();c.read(case);s=c['pcd']
for key,env in [('schur_mode','SCHUR_MODE'),('schur_smoother','SCHUR_SMOOTHER'),('aux_smoother','AUX_SMOOTHER'),('aux_cycles','AUX_CYCLES'),('momentum_pairs','A_PAIRS')]: os.environ[env]=s[key]
mode=s.get('momentum_nut','projected').strip().lower()
if mode not in ('projected','direct_qp'):raise ValueError('momentum_nut must be projected or direct_qp')
os.environ.pop('DIRECT_NUT_QP',None)
if mode=='direct_qp':os.environ['DIRECT_NUT_QP']='1'
wall_mode=s.get('wall_normal_mode','strong_transverse')
if wall_mode not in ('strong_transverse','bf2_integrated'):raise ValueError('invalid wall_normal_mode')
os.environ.pop('WALL_BF2',None)
if wall_mode=='bf2_integrated':os.environ['WALL_BF2']='1'
conv=s.get('momentum_convection','advective')
if conv not in ('advective','skew'):raise ValueError('invalid momentum_convection')
os.environ.pop('SKEW_MOMENTUM',None)
if conv=='skew':os.environ['SKEW_MOMENTUM']='1'
os.environ.pop('MOMENTUM_SUPG',None)
if s.getboolean('momentum_supg',False):os.environ['MOMENTUM_SUPG']='1'
os.environ.pop('SUPG_PRECOND_ONLY',None)
if s.getboolean('supg_precond_only',False):
 if s.getboolean('momentum_supg',False):raise ValueError('H468 requires momentum_supg=false')
 os.environ['SUPG_PRECOND_ONLY']='1'
 print('H468 SUPG preconditioner only (MCGS and Schur diagonal)',flush=True)
print('H461 momentum_supg=',s.getboolean('momentum_supg',False), 'strong_viscosity=projected_nut (same as PSPG)',flush=True)
gd=s.get('graddiv_mode','full')
if gd not in ('full','projected_dg0'):raise ValueError('invalid graddiv_mode')
os.environ.pop('GRADDIV_PROJECTED',None)
if gd=='projected_dg0':os.environ['GRADDIV_PROJECTED']='1'
os.environ['GRADDIV_GAMMA']=str(float(s.get('graddiv_gamma','0')))
os.environ['VMS_GRADDIV_SCALE']=str(float(s.get('vms_graddiv_scale','1')))
os.environ['BF2_VMS_GRADDIV_SCALE']=str(float(s.get('bf2_vms_graddiv_scale',s.get('vms_graddiv_scale','1'))))
os.environ['BF2_GRADDIV_GAMMA']=str(float(s.get('bf2_graddiv_gamma',s.get('graddiv_gamma','0'))))
os.environ.pop('FROZEN_SCHUR_MODES',None)
if s.get('frozen_schur_modes','').strip():
 import hashlib
 mesh_hash=hashlib.sha256(pathlib.Path(s['mesh']).read_bytes()).hexdigest()
 if mesh_hash!=s.get('frozen_schur_mesh_sha256',''):raise ValueError('frozen Schur modes must match their exact source mesh; regenerate for another mesh')
 os.environ['FROZEN_SCHUR_MODES']=s['frozen_schur_modes']
general=s.getboolean('general_geometry',False)
if s.get('pcd_frame_file','').strip():os.environ['PCD_FRAME_FILE']=s['pcd_frame_file']
else:os.environ.pop('PCD_FRAME_FILE',None)
if s.getboolean('nodal_block_pcd',False):os.environ['NODAL_BLOCK_PCD']='1'
else:os.environ.pop('NODAL_BLOCK_PCD',None)
if s.getboolean('zero_initial_velocity',False):os.environ['ZERO_INITIAL_VELOCITY']='1'
else:os.environ.pop('ZERO_INITIAL_VELOCITY',None)
if s.getboolean('diagnostic_frozen_lu',False):os.environ['DIAGNOSTIC_FROZEN_LU']='1'
else:os.environ.pop('DIAGNOSTIC_FROZEN_LU',None)
if general:os.environ['GENERAL_GEOMETRY']='1'
else:os.environ.pop('GENERAL_GEOMETRY',None)
os.environ["PCD_INNER_RTOL"]=s.get("pcd_inner_rtol","0")
os.environ["PCD_INNER_MAXIT"]=s.get("pcd_inner_maxit","100")
if s.getboolean("nodal_block_pcd",False) and "momentum_precond" not in s:raise ValueError("Use momentum_precond=block_true; H455 retains scalar global Schur")
os.environ["MOMENTUM_PRECOND"]=s.get("momentum_precond","scalar_true")
os.environ["MOMENTUM_DAMPING"]=s.get("momentum_damping","0.2")
os.environ["SCHUR_INNER_RTOL"]=s.get("schur_inner_rtol",s.get("pcd_inner_rtol","0"))
os.environ["SCHUR_MAXIT"]=s.get("schur_maxit",s.get("pcd_inner_maxit","100"))
os.environ["PCD_OUTER_MAXIT"]=s.get("pcd_outer_maxit","50")
interval=s.getint('checkpoint_interval',10)
if interval<0:raise ValueError('checkpoint_interval must be >=0')
os.environ['H458_CHECKPOINT_INTERVAL']=str(interval)
mesh_sha=hashlib.sha256(pathlib.Path(s['mesh']).read_bytes()).hexdigest()
restart=s.get('restart_from','').strip();offset=0
os.environ.pop('H458_RESTART',None);os.environ.pop('H458_RESTART_OFFSET',None)
if restart:
 r=pathlib.Path(restart).resolve()
 if restart=='latest':
  candidates=[p for p in pathlib.Path('results_h447').glob('*/checkpoints/it_*') if p.is_dir() and (p/'state.txt').exists() and not p.name.endswith('.tmp')]
  candidates=[p for p in candidates if (p.parent.parent/'CHECKPOINT_ID.json').exists() and json.loads((p.parent.parent/'CHECKPOINT_ID.json').read_text())['mesh_sha256']==mesh_sha]
  if not candidates:raise ValueError('no checkpoint matching mesh')
  r=max(candidates,key=lambda p:p.stat().st_mtime).resolve()
 parent=r.parent.parent if r.parent.name=='checkpoints' else r
 old=configparser.ConfigParser();old.read(parent/'CASE_AT_LAUNCH.case')
 if 'pcd' not in old:raise ValueError('restart needs original CASE_AT_LAUNCH.case')
 old=old['pcd'];oldid=parent/'CHECKPOINT_ID.json'
 oldhash=json.loads(oldid.read_text())['mesh_sha256'] if oldid.exists() else hashlib.sha256(pathlib.Path(old['mesh']).read_bytes()).hexdigest()
 if oldhash!=mesh_sha:raise ValueError('restart mesh mismatch')
 for k,default in [('model','tau'),('nu',''),('nonlinear_gauss_order','3'),('wall_normal_mode','strong_transverse'),('momentum_convection','advective'),('momentum_nut','projected'),('graddiv_mode','full'),('vms_graddiv_scale','1'),('graddiv_gamma','0'),('bf2_vms_graddiv_scale','1'),('bf2_graddiv_gamma','0'),('general_geometry','false'),('frozen_schur_modes',''),('inlet_profile','uniform'),('inlet_power_denominator','7'),('inlet_radius','.5'),('inlet_bulk_velocity','1'),('inlet_turbulence_intensity','.05'),('inlet_turbulence_length','.07'),('wall_distance_tolerance','2e-5')]:
  a,b=old.get(k,default),s.get(k,default)
  try: same=float(a)==float(b)
  except ValueError: same=a.strip().lower()==b.strip().lower()
  if not same:raise ValueError(f'restart physics mismatch {k}: {a} vs {b}')
 for name in ('solution.txt','k.txt','w.txt'):
  if not (r/name).is_file():raise ValueError(f'missing restart field {r/name}')
 if (r/'state.txt').exists():offset=int((r/'state.txt').read_text().split()[0])
 else:
  if not (r/'summary.json').exists():raise ValueError('legacy warm start requires completed run summary.json')
  oldsummary=json.loads((r/'summary.json').read_text());offset=int(oldsummary.get('end_iteration',oldsummary['outer_updates']))
  print('H458 legacy warm start: wall state reconstructed; not bitwise continuation',flush=True)
 if old.getboolean('momentum_supg',False)!=s.getboolean('momentum_supg',False):
  if not s.getboolean('allow_supg_warm_start',False):raise ValueError('SUPG physics changed; set allow_supg_warm_start=true for an intentional warm start')
  print('H461 SUPG physics-change warm start; saved residual normalization retained',flush=True)
 os.environ['H458_RESTART']=str(r);os.environ['H458_RESTART_OFFSET']=str(offset)
 print('H458 selected restart',r,'offset',offset,flush=True)
out=pathlib.Path(s['output']+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);(out/'DEVELOPED_INLET_ID.json').write_bytes(pathlib.Path('build_h492/DEVELOPED_INLET_ID.json').read_bytes());(out/'CASE_AT_LAUNCH.case').write_text(case.read_text()); print('H447_OUTPUT',out,flush=True);(out/'CHECKPOINT_ID.json').write_text(json.dumps(dict(mesh_sha256=mesh_sha,offset=offset,restart_from=os.environ.get('H458_RESTART','')),indent=2))
if s.getboolean('live_gui',True):
 try:
  py=pathlib.Path('.venv_post/bin/python').resolve()
  if not py.exists():py=sys.executable
  subprocess.Popen([str(py),'LIVE_H485.py',str(out.resolve())],stdout=subprocess.DEVNULL,stderr=(out/'live_gui.log').open('w'),start_new_session=True)
 except OSError as e:print('H483 GUI launch failed:',e,flush=True)
mesh=s['mesh']; cmd=['./pcd_export_h492',mesh,str(out),s['model'],s['nonlinear_gauss_order'],s['nu'],s['max_outer'],'.001',s['outer_rtol'],'.2','.2','11','1','1','simple','.5','.1','.5','1e-12',s['scalar_rtol'],'100','50',s['scalar_max_iterations'],s['scalar_damping'],s['field_ur'],s['k_ur'],s['tau_ur'],'0'];linear=float(s['linear_rtol']);res=[];phys=[];start=time.perf_counter()
import numpy as np
def monitor(mesh,folder):
 oldargv=sys.argv
 try:
  sys.argv=['POST_H4.py',str(mesh),str(folder)]
  with contextlib.redirect_stdout(io.StringIO()):runpy.run_path('POST_H4.py',run_name='__main__')
 finally:sys.argv=oldargv
# Preserve correct viscosity for the inherited postprocessor.
for folder in [out,out/'current']:
 folder.mkdir(exist_ok=True);(folder/'case.ini').write_text('[h4]\nnu = '+s['nu']+'\nwall_normal_mode = '+wall_mode+'\n')
with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PCD_PIPE':'1','PCD_FAST':'1'}) as proc, (out/'run.log').open('w') as log:
 def say(line): print(line,flush=True);log.write(line+'\n');log.flush()
 try:
  for line in proc.stdout:
   say(line.rstrip())
   if line.startswith('H44_OUTER ') and not res and not (out/'H492_STARTUP.json').exists():
    (out/'H492_STARTUP.json').write_text(json.dumps({'first_outer_seconds':time.perf_counter()-start},indent=2))
   if line.startswith('PCD_FGMRES ') and not res:
    p=out/'H492_STARTUP.json'; d=json.loads(p.read_text()) if p.exists() else {};d['first_pcd_complete_seconds']=time.perf_counter()-start;p.write_text(json.dumps(d,indent=2))
   if line.startswith('PCD_HISTORY ') and (not general or mesh.startswith('meshes/h447_50D_RE')):
    _,it,folder=line.split();folder=pathlib.Path(folder)
    if int(it)%10!=0 and int(it)!=offset+int(s['max_outer']):continue
    monitor(mesh,folder)
    row=json.loads((folder/'physical_metrics.json').read_text());row['iteration']=int(it);phys.append(row)
    say('H447_DARCY it=%s wall=%.9g pressure=%.9g fluxError=%.6g wallErrPct=%.4f pressureErrPct=%.4f'%(it,row['wall_f'],row['pressure_drop_f'],row['global_flux_error'],100*(row['wall_f']/row['Moody_smooth']-1),100*(row['pressure_drop_f']/row['Moody_smooth']-1)))
    if int(it)%100==0:say('H447_QUARTERS it='+it+' '+ ' '.join('Q%d wall=%+.3f%% slope=%+.3f%%'%(q['segment'],q['wall_error_pct'],q['slope_error_pct']) for q in row['quarters']))
    (out/'darcy_history.json').write_text(json.dumps(phys,indent=2))
   if line.startswith('PCD_HISTORY ') and general and mesh.endswith('H453_rotated.msh'):
    _,it,folder=line.split();it=int(it);folder=pathlib.Path(folder)
    if it%10==0:
     subprocess.run([sys.executable,'POST_ROTATED_50D.py',str(folder)],stdout=subprocess.DEVNULL,check=True)
     row=json.loads((folder/'straight_frame_post'/'physical_metrics.json').read_text());row['iteration']=it;phys.append(row)
     say('H455_DARCY it=%s wallErrPct=%.4f pressureErrPct=%.4f'%(it,100*(row['wall_f']/row['Moody_smooth']-1),100*(row['pressure_drop_f']/row['Moody_smooth']-1)))
     if it%100==0:say('H455_QUARTERS it='+str(it)+' '+' '.join('Q%d wall=%+.3f%% slope=%+.3f%%'%(q['segment'],q['wall_error_pct'],q['slope_error_pct']) for q in row['quarters']))
     (out/'darcy_history.json').write_text(json.dumps(phys,indent=2))
   if line.startswith('PCD_FGMRES '):
    r=json.loads(line.split(' ',1)[1]);res.append(r);(out/'history.json').write_text(json.dumps(res,indent=2))
    if r['drop']>linear:say('LIGHT_PCD_LINEAR_MISS')
   if line.startswith('PCD_REQUEST '):raise RuntimeError('unexpected legacy file exchange')
 except Exception:
  proc.kill();raise
 code=proc.wait()
if (out/'solution.txt').exists():
 subprocess.run([sys.executable,'POST_GENERAL.py' if general else 'POST_H4.py',mesh,str(out)],check=True)
 subprocess.run([sys.executable,'audit_div.py',mesh,str(out)],check=True)
if general and mesh.startswith('meshes/h447_50D_RE') and (out/'solution.txt').exists():
 subprocess.run([sys.executable,'POST_H4.py',mesh,str(out)],check=True)
 row=json.loads((out/'physical_metrics.json').read_text());row['iteration']=offset+len(res)
 if phys and phys[-1]['iteration']==offset+len(res):phys[-1]=row
 else:phys.append(row)
 (out/'darcy_history.json').write_text(json.dumps(phys,indent=2))
if general and mesh.endswith('H453_rotated.msh') and (out/'solution.txt').exists():
 subprocess.run([sys.executable,'POST_ROTATED_50D.py',str(out)],check=True)
 row=json.loads((out/'straight_frame_post'/'physical_metrics.json').read_text());row['iteration']=offset+len(res)
 if phys and phys[-1]['iteration']==offset+len(res):phys[-1]=row
 else:phys.append(row)
 (out/'darcy_history.json').write_text(json.dumps(phys,indent=2))
summary=dict(exit_code=code,outer_updates=len(res),start_iteration=offset,end_iteration=offset+len(res),monolithic_iterations=sum(r['iterations'] for r in res),linear_misses=sum(r['drop']>linear for r in res),momentum_pairs=sum(r['momentum_sweep_pairs'] for r in res),aux_vcycles=sum(r['aux_vcycles'] for r in res),schur_vcycles=sum(r['schur_cycles'] for r in res),wall_clock_seconds=time.perf_counter()-start)
(out/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item()));print('H447_SUMMARY',json.dumps(summary,default=lambda x:x.item()),flush=True);sys.exit(code)
