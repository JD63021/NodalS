import pathlib,sys,json,numpy as np
root=pathlib.Path(__file__).resolve().parent
out=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else max((root/'results').glob('shellsphere_dd6*/history.json'),key=lambda p:p.stat().st_mtime).parent
# Reuse original physical postprocessor and add distributed phase timings.
import subprocess
subprocess.run([sys.executable,str(root/'POST_DD6_PHYSICAL.py'),str(out)],check=True)
if (out/'result.json').exists():
 d=json.loads((out/'result.json').read_text());rows=d['cycle_timings'][-10:];print('DD6 tracked phase peak per GPU MB:',np.asarray(d['rank_phase_peak_bytes'])/1e6);print('Last 10 cycles phase mean seconds:')
 for k in rows[-1]['phase']:print(' ',k,np.mean([r['phase'][k] for r in rows]))
 print('Owner-row host CSR setup and stage field transfers remain; phase peaks are tracked allocations, not total driver memory.')

 print("Stop reason:",d.get("stop_reason"),"momentum tolerance misses:",d.get("momentum_misses"))
 h=json.loads((out/"history.json").read_text());print("it full predictor relative  iterations  momentum miss  Schur residual  continuity ratio  coupling defect")
 for r in h:
  if r["it"]==h[-1]["it"] or "nonlinear_mom" in r:print(r["it"],r.get("full_momentum_predictor_relative"),r.get("momentum_iterations"),r.get("momentum_miss"),r.get("pressure_schur_residual_ratio"),r.get("pressure_corrected_continuity_ratio"),r.get("pressure_coupling_defect_ratio"))

 if h[-1].get('momentum_sweep_seconds') is not None:
  sample=h[-10:];print('Coupled momentum rank allocations MB (last cycle):',[r['tracked_bytes']/1e6 for r in h[-1]['momentum_rank_setup']]);print('Coupled momentum rank nnz:',[r['nnz'] for r in h[-1]['momentum_rank_setup']]);print('Mean momentum sweeps and final residual check seconds:',np.mean([r['momentum_sweep_seconds'] for r in sample]));print('Mean staged halo bytes per momentum predictor:',np.mean([r['momentum_halo_bytes'] for r in sample]));print('Maximum full predictor residual ratio:',max(r['full_momentum_predictor_relative'] for r in h));print('Fixed sweep predictor: no prescribed momentum convergence tolerance.')
