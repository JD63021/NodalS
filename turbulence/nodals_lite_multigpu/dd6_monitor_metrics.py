"""Read-only monitor instrumentation; no numerical settings or extra assembly."""
import math, os, subprocess, sys
from pathlib import Path
import numpy as np

def wall_metrics(w, area, inlet_area, inlet_flux):
    # WallState: ut[3], speed, fr (u_tau), beta, yp, omega.
    # u_tau^2 is model shear per unit density, not the integrated vector traction.
    mean=float(np.average(np.square(w[:,4]),weights=area))
    ub=-float(inlet_flux)/float(np.sum(inlet_area))
    return dict(wall_model_shear_kinematic=mean,
                wall_model_cf=2*mean/(ub*ub) if ub else None,
                inlet_bulk_speed=ub)

def residual_metrics(row,base,r0,bn,kiinfo,tiinfo):
    # Same norms as existing reported nonlinear residual, before division by base.
    # Transport/Schur values are frozen linear solve residuals, not nonlinear residuals.
    d=dict(nonlinear_mom_abs=row['nonlinear_mom']*base[0],
           nonlinear_cont_abs=row['nonlinear_cont']*base[1],
           momentum_linear_abs=row['full_momentum_predictor_relative']*r0,
           pressure_linear_abs=row['pressure_true_rtol']*bn)
    for key, info in [('k',kiinfo),('tau',tiinfo)]:
        d[key+'_linear_abs']=float(info.get('initial_residual',0.))*float(info['true_relative_residual'])
    return {k:float(v) if math.isfinite(v) else None for k,v in d.items()}

def launch_monitor(out,cfg):
    log=Path(out)/'nodals_monitor_errors.log'
    try:
        interval=float(cfg.get('monitor_interval',2.0))
        if not math.isfinite(interval) or interval<0.2:raise ValueError('monitor_interval must be >= 0.2 seconds')
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            log.write_text('No desktop display; use RUN_DD6_MONITOR.sh --run ... or --snapshot.\n')
            return
        script=Path(__file__).with_name('nodals_live_monitor.py')
        with log.open('a') as f:
            subprocess.Popen([sys.executable,str(script),'--run',str(Path(out).resolve()),'--interval',str(interval)],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    except Exception as exc:
        try:
            with log.open('a') as f:f.write(f'Monitor launch failed: {exc}\n')
        except OSError:pass
        print('DD6 monitor unavailable; continuing solver:',exc,flush=True)
