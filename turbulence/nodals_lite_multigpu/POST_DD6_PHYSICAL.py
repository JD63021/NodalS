import argparse,json,pathlib,numpy as np
from POST_PIPE50 import divergence
root=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('run',nargs='?');a=p.parse_args();out=pathlib.Path(a.run) if a.run else max((root/'results').glob('shellsphere*/history.json'),key=lambda f:f.stat().st_mtime).parent;cfg=json.loads((out/'case.json').read_text());h=json.loads((out/'history.json').read_text());print('Run:',out,'last saved',h[-1]['it']);print('Case:',cfg['mesh'],'inlet_speed',cfg.get('inlet_speed'),'nu',cfg['nu']);print('it   dP        Q_in       Q_out      flux%      y+       mom        cont        PCG k/tau   pressure/k/tau residual')
for r in h:
 if 'dp' in r:print(f'{r["it"]:4d} {r["dp"]:+.7g} {r["inlet_flux"]:+.6g} {r["outlet_flux"]:+.6g} {r["outlet_flux_error_pct"]:+.5g} {r["yp"]:.4g} {r["nonlinear_mom"]:.3e} {r["nonlinear_cont"]:.3e} {r["pcg"]:3d} {r["k_iterations"]}/{r["tau_iterations"]} {r["pressure_true_rtol"]:.3e}/{r["k_true_rtol"]:.3e}/{r["tau_true_rtol"]:.3e}')
print('Pressure/scalar misses',sum(r['pressure_misses'] for r in h),sum(r['scalar_misses'] for r in h),'last changes',*[h[-1][k] for k in ['flow_change','k_change','tau_change']]);print('wall mean normal',next(r['max_face_mean'] for r in reversed(h) if 'max_face_mean' in r));
if (out/'result.json').exists():
 d=json.loads((out/'result.json').read_text());print('Peak tracked GPU/native MB',d['peak_native_buffer_bytes']/1e6,'mean last 10 production seconds',np.mean([r['seconds'] for r in d['cycle_timings'][-10:]]),'nonlinear criterion met (fixed runs do not stop early)',max(h[-1]['flow_change'],h[-1]['k_change'],h[-1]['tau_change'])<cfg['outer_rtol'] and max(d['final_mom_rtol'],d['final_cont_rtol'])<=cfg['global_rtol'])
mesh=pathlib.Path(cfg['mesh']);mesh=mesh if mesh.is_absolute() else root/mesh
if (out/'checkpoint.npz').exists():
 with np.load(mesh) as m,np.load(out/'checkpoint.npz') as c:
  print('Physical divergence at checkpoint iteration',int(c['it']));divergence(m,c,cfg['bf3'])
else:print('No restart checkpoint written yet; physical divergence unavailable until checkpoint.')
print('VTU:',*[str(q) for q in sorted((out/'vtu').glob('*.vtu'))],sep='\n')
