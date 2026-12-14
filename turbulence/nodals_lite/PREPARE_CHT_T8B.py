#!/usr/bin/env python3
"""Copy proven flow case and T8 thermal settings into two editable cases."""
import json
from pathlib import Path
c=json.loads(Path('cases/thermal_T8_cht.case').read_text());c.update(output='results/thermal_T8B_frozen',linear_rtol=.1,linear_maxiter=300,outer_thermal_rtol=1e-4,energy_accept_pct=.1,temperature_accept_K=.05,frozen_updates=30,thermal_relaxation=1.,verify_lu=True,thermal_backend='gpu',preconditioner='mcgs')
Path('cases/thermal_T8B_frozen.case').write_text(json.dumps(c,indent=2)+'\n')
f=json.loads(Path('cases/t3_pipe50_ktau.case').read_text());f.update(output='results/t8b_pipe50_ktau_cht',momentum_rtol=.1,pressure_rtol=.1,scalar_rtol=.1,simple_rtol=.1,outer_maxiter=600,fixed_iterations=True,fixed_run_outputs=True,restart_checkpoint=None,live_monitor=False,report_every=10,thermal=c)
Path('cases/t8b_pipe50_ktau_cht.case').write_text(json.dumps(f,indent=2)+'\n');print('Created cases/thermal_T8B_frozen.case and cases/t8b_pipe50_ktau_cht.case')
