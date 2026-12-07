#!/usr/bin/env python3
"""Live physical convergence view; --save produces a headless PNG instead."""
import argparse,csv,sys,pathlib as P
parser=argparse.ArgumentParser();parser.add_argument('run',nargs='?');parser.add_argument('--save',action='store_true');args=parser.parse_args()
root=P.Path(__file__).resolve().parent
runs=[p for p in (root/'results_h447').glob('H484_ENAYET_*') if (p/'CASE_AT_LAUNCH.case').is_file()]
if not args.run and not runs:raise SystemExit('No H484 runs yet. Start RUN_H484.py first.')
run=P.Path(args.run).resolve() if args.run else max(runs,key=lambda p:(p/'CASE_AT_LAUNCH.case').stat().st_mtime)
import matplotlib
if args.save:matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
fig,axs=plt.subplots(2,2,figsize=(12,8));fig.suptitle(run.name,fontsize=11);fig.subplots_adjust(hspace=.35,wspace=.32,top=.90,bottom=.09)
fields=['iteration','momentum','continuity','k','omega_or_tau','change','p_in','p_out','delta_p','wall_drag_magnitude','mean_wall_shear','cf_area_mean','yplus_mean']
last=None
def data():
 f=run/'physical_history.csv'
 if not f.exists():return np.empty((0,len(fields)))
 rows=[]
 with f.open() as fh:
  for r in csv.DictReader(fh):
   try:rows.append([float(r[k]) for k in fields])
   except (ValueError,TypeError,KeyError):continue # last line can be incomplete during write
 return np.asarray(rows).reshape(-1,len(fields))
def draw(_=0):
 global last
 a=data()
 if not len(a):
  axs[0,0].set_title('Waiting for first nonlinear update');return
 if last==len(a):return
 last=len(a);it=a[:,0]
 for ax in axs.ravel():ax.clear();ax.grid(True,alpha=.25);ax.set_xlabel('Outer iteration')
 for j,label in enumerate(['Momentum','Continuity','k','omega / tau','Field change'],1):axs[0,0].semilogy(it,np.maximum(a[:,j],1e-30),label=label)
 axs[0,0].legend(fontsize=8);axs[0,0].set_title('Nonlinear residuals / change')
 axs[0,1].plot(it,a[:,8],label='Computed inlet − outlet');axs[0,1].axhline(.198274565,color='k',ls='--',label='OF12 boundary-patch reference');axs[0,1].legend(fontsize=8);axs[0,1].set_title(f'Kinematic pressure drop: {a[-1,8]:.6g} m²/s²');axs[0,1].set_ylabel('Δp / density (m²/s²)')
 axs[1,0].plot(it,a[:,9]);axs[1,0].set_title(f'Integrated wall traction magnitude: {a[-1,9]:.6g}');axs[1,0].set_ylabel('∫|τw/ρ| dA (m⁴/s²)')
 axs[1,1].plot(it,a[:,11]);axs[1,1].set_title(f'Area-mean skin friction coefficient: {a[-1,11]:.6g}');axs[1,1].set_ylabel('Cf = 2 mean(|τw/ρ|) / Ub²')
 # Last-window range: physical settling is independent of residual tolerance.
 if len(a)>=25:
  b=a[-25:]; dp=100*np.ptp(b[:,8])/max(abs(b[-1,8]),1e-30); drag=100*np.ptp(b[:,9])/max(abs(b[-1,9]),1e-30)
  fig.suptitle(f'{run.name}\nLast 25 samples: Δp range {dp:.3g}% | wall drag range {drag:.3g}%',fontsize=10)
 fig.canvas.draw_idle()
if args.save:
 draw();dest=run/'CONVERGENCE_HISTORY.png';fig.savefig(dest,dpi=180);print(dest)
else:
 # Retain animation object; closing the window does not stop the solver.
 anim=FuncAnimation(fig,draw,interval=2000,cache_frame_data=False);plt.show()
