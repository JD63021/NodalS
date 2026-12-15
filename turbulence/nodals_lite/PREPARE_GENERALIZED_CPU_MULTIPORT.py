"""Internal native multiport regression based on the independently tested cube fixture."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'generalized_cpu'))
from test_cpu_generalized_components import cfg,g,port,X,E,m
# The component fixture has two velocity inlets, two pressure outlets, two walls.
# Use unequal outlet pressures, and a small Re laminar problem.
cfg['boundaries']['out_a']['pressure_Pa']=5.
cfg['boundaries']['out_b']['pressure_Pa']=-5.
mesh=ROOT/'meshes/generalized_cpu_laminar_multiport.npz'
mesh.parent.mkdir(parents=True,exist_ok=True);np.savez(mesh,**m)
base=json.loads((ROOT/'cases/generalized_cpu_pipe50_re10000_nr2_nz16.case').read_text())
base.update(cfg)
base.update(mesh=str(mesh),output=str(ROOT/'results/generalized_cpu_laminar_multiport'),flow_model='laminar',bf3=False,wall_sampling='none',cpu_threads=2,host_threads=2,wall_threads=2,live_monitor=False,
    pipe50_diagnostics=False,pressure_rtol=1e-6,scalar_rtol=1e-3,simple_rtol=1e-4,pressure_relaxation=.5,flow_relaxation=.7,
    outer_maxiter=180,outer_rtol=1e-4,global_rtol=1e-3,fixed_iterations=False,report_every=10,force_every=20)
case=ROOT/'cases/generalized_cpu_laminar_multiport.case';case.write_text(json.dumps(base,indent=2))
print('Native laminar multiport fixture',case,flush=True)
