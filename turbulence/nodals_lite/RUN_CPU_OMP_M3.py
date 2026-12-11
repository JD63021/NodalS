#!/usr/bin/env python3
"""Compare frozen SST kernels and full nonlinear CPU runs in separate processes."""
import argparse, json, os, sys, subprocess, datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LIB=ROOT/'build/cpu_omp_m3'

def worker(case,arm):
 import ctypes as ct
 import numpy as np
 from native import Native,ElementParams,arr
 from mesh_input import boundary
 from wall_distance import evaluate
 from formulation import formulation_mode
 from run_sudo_s3_production import run
 cfg=json.loads(case.read_text());threads=int(cfg['cpu_threads']);out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
 os.environ['NODALS_BF3_MOMENTS']='full32_wall_split'
 lib=ct.CDLL(str(LIB/arm/'libsimple_cpu.so'))
 assert lib.simple_is_cuda()==0
 if arm=='omp':
  lib.nodals_m2_set_threads.argtypes=[ct.c_int];lib.nodals_m2_set_threads.restype=ct.c_int
  actual=lib.nodals_m2_set_threads(threads)
  if actual!=threads:raise RuntimeError(f'Requested {threads} threads, got {actual}')
 else:actual=1
 print('M3 native CPU threads:',actual,flush=True)
 # Audit the current mesh, without altering the nonlinear initial state.
 m=np.load(cfg['mesh']);X=arr(m['X']);E=arr(m['E'],np.int32).copy();n=len(X)
 J=X[E[:,1:]]-X[E[:,:1]];neg=np.linalg.det(J)<0;E[neg,1:3]=E[neg,1:3][:,::-1];del J
 faces,owner,opp=boundary(E)
 key=lambda f: set(map(tuple,np.sort(f,axis=1).tolist()))
 wallkeys=key(m['wall_faces']);inletkeys=key(m['inlet_faces'])
 w=np.array([tuple(f) in wallkeys for f in faces]);i=np.array([tuple(f) in inletkeys for f in faces]);mask=np.zeros(len(E),np.int32);np.bitwise_or.at(mask,owner[w],1<<opp[w]);wf=faces[w]
 form=formulation_mode(cfg);d,off,_=evaluate(X,E,wf,mask,light=True,threads=threads,packed=True,formulation=form)
 native=Native(X,E,mask,ElementParams(cfg['nu'],cfg['graddiv'],cfg['supg'],cfg['pspg'],1,form),'cpu',d,True,fast_interior=2,host_lean=True,dist_offsets=off,nut_projection='dedicated',scalar_execution='split')
 # Smooth nonuniform positive frozen fields; same input on both arms.
 x,y,z=X.T;u=arr(np.r_[1+.1*y+.05*z,.02*np.sin(x),.01*np.cos(x+y)]);k=arr(cfg['inlet_k']*(1+.1*np.sin(x)+.2*y));tau=arr(cfg['inlet_tau']*(1+.1*np.cos(x)+.1*z))
 values={};info={};inlet=np.unique(faces[i]);wall=np.unique(wf)
 import time
 for mode,name in [(0,'k'),(1,'tau')]:
  t=time.perf_counter();A,b=native.scalar(u,k,tau,mode);elapsed=time.perf_counter()-t
  values[name+'_matrix']=A.data.copy();values[name+'_rhs']=b.copy()
  fixed=inlet if mode==0 else np.union1d(inlet,wall);free=np.setdiff1d(np.arange(n),fixed);M=A[free][:,free].tocsr();target=(k if mode==0 else tau)[free];rhs=arr(M@target);old=arr(target*.9)
  t=time.perf_counter();sol,it,rel=native.bic(M,rhs,old,1e-7,600);solve_s=time.perf_counter()-t
  actual_rel=float(np.linalg.norm(rhs-M@sol)/max(np.linalg.norm(rhs-M@old),1e-300))
  if not np.isfinite(actual_rel) or actual_rel>1.1e-7 or abs(actual_rel-rel)>1e-8:raise RuntimeError(f'{name} frozen BiCGStab residual {actual_rel}, reported {rel}')
  values[name+'_solution']=sol;info[name]=dict(assembly_s=elapsed,bic_s=solve_s,bic_iterations=it,true_relative_residual=actual_rel)
 values['static_scalar']=native.static_scalar.data.copy()
 t=time.perf_counter();values['nut']=native.scalar(u,k,tau,2);values['nut_den']=native.nut_den.copy();values['nut_second']=native.scalar(u,k*1.1,tau,2);info['nut_s']=time.perf_counter()-t
 if not all(np.all(np.isfinite(v)) for v in values.values()) or np.any(values['nut']<0) or np.any(values['nut_den']<=0):raise RuntimeError('Invalid frozen scalar output')
 np.savez(out/'frozen_scalar.npz',**values);(out/'frozen_scalar.json').write_text(json.dumps(info,indent=2));print('Frozen scalar audit:',json.dumps(info),flush=True)
 del native,m,X,E,d,off,values,A,M
 # Actual full nonlinear RANS using the existing production runner, not a rewritten solver.
 rc=run(cfg)
 if rc!=0:raise SystemExit(rc)

def main(a):
 import numpy as np
 cfg=json.loads(a.case.read_text());threads=int(cfg.get('cpu_threads',32))
 if threads<1 or threads>256:raise ValueError('cpu_threads must be 1..256')
 # This milestone builds just the production full32 split-wall CPU variant.
 required={'backend':'cpu','bf3':True,'bf3_precision':'full32','scalar_reconstruction':'direct','wall_profile':'split','optimized_quadrature':True,'fast_interior':2,'momentum_mode':'coupled','amg_backend':'legacy','scalar_execution':'split','nut_projection':'dedicated'}
 for k,v in required.items():
  if cfg.get(k)!=v:raise ValueError(f'M3 audit requires {k}={v!r}; other build variants are not included')
 if not cfg.get('fixed_iterations') or any(cfg.get(k) for k in ('g4c2','g4d1','compact_segregated','g4c_schur')):raise ValueError('M3 comparison uses fixed iterations and non-fused full coupled path')
 root=Path(cfg['output']).expanduser();root=root if root.is_absolute() else ROOT/root
 out=root/('run_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
 arms=['omp'] if a.single else ['serial','omp'];reports={}
 for arm in arms:
  t=1 if arm=='serial' else threads;child=out/arm;child.mkdir();cc=dict(cfg,cpu_threads=t,host_threads=t,wall_threads=t,output=str(child));f=child/'launch.case';f.write_text(json.dumps(cc,indent=2));env=dict(os.environ,NODALS_CPU_OMP_LIBDIR=str(LIB/arm),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(t),OMP_DYNAMIC='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1');env.setdefault('OMP_PLACES','cores');env.setdefault('OMP_PROC_BIND','close');env.setdefault('OMP_SCHEDULE','static')
  print(f'\nRUN {arm} {t} threads: {child}',flush=True)
  subprocess.run([sys.executable,str(Path(__file__).resolve()),str(f),'--worker',arm],env=env,cwd=ROOT,check=True)
  r=json.loads((child/'result.json').read_text());h=json.loads((child/'history.json').read_text());c=np.load(child/'checkpoint.npz');valid=all(np.all(np.isfinite(c[k])) for k in ('u','p','k','tau','nut')) and np.all(c['k']>0) and np.all(c['tau']>0) and np.all(c['nut']>=0) and r['steps']==cfg['outer_maxiter']
  if not valid:raise RuntimeError(f'{arm} incomplete or invalid RANS')
  times=[v['seconds'] for v in r['cycle_timings']];warm=times[min(5,len(times)-1):];reports[arm]=dict(threads=t,steps=r['steps'],median_production_s=float(np.median(warm)),loop_seconds=r['loop_seconds'],dp=r['dp'],flux_error_pct=r['outlet_flux_error_pct'],yplus=r['yp'],final_mom=r['final_mom_rtol'],final_cont=r['final_cont_rtol'],pressure_misses=r['pressure_misses'],scalar_misses=r['scalar_misses'],amg_levels=r['amg_levels'],timing=r['timing'],frozen=json.loads((child/'frozen_scalar.json').read_text()))
 result=dict(runs=reports,completed=True,comparison_performed=not a.single);passed=True
 if not a.single:
  def check(x,y,lim):
   diff=y-x;rel=float(np.linalg.norm(diff)/max(np.linalg.norm(x),1e-30));mx=float(np.max(np.abs(diff)));return dict(relative_l2=rel,max_abs=mx,limit=lim,pass_=bool(np.isfinite(rel) and (rel<=lim or mx<=1e-13)))
  s=np.load(out/'serial/frozen_scalar.npz');o=np.load(out/'omp/frozen_scalar.npz');frozen={k:check(s[k],o[k],2e-6 if k.endswith('solution') else 1e-10) for k in s.files}
  s=np.load(out/'serial/checkpoint.npz');o=np.load(out/'omp/checkpoint.npz');fields={k:check(s[k],o[k],1e-4) for k in ('u','p','k','tau','nut')};passed=all(v['pass_'] for v in [*frozen.values(),*fields.values()]);result.update(numerical_pass=passed,frozen_checks=frozen,final_field_checks=fields,production_speedup=reports['serial']['median_production_s']/reports['omp']['median_production_s']);print('Frozen and nonlinear parity:',json.dumps(dict(frozen=frozen,fields=fields),indent=2),flush=True)
 else:result['numerical_pass']=None
 (out/'summary.json').write_text(json.dumps(result,indent=2));print('M3',('PASS' if passed else 'PARITY REVIEW REQUIRED') if not a.single else 'RUN COMPLETED (no serial comparison)',out/'summary.json',flush=True)
 if not passed:raise SystemExit(1)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('case',type=Path);p.add_argument('--single',action='store_true');p.add_argument('--worker',choices=['serial','omp']);a=p.parse_args()
 if a.worker:worker(a.case,a.worker)
 else:main(a)
