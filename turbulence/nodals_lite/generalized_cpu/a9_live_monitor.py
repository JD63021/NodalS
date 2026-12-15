#!/usr/bin/env python3
"""DD6 adaptation of NodalS live monitor, using atomic history.json snapshots."""
import argparse,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def select_run(case=None):
    if case:
        prefix=Path(json.loads(Path(case).read_text())['output'])
        if not prefix.is_absolute():prefix=ROOT/prefix
        candidates=[p for p in prefix.parent.glob(prefix.name+'_*') if (p/'case.json').is_file()]
    else:
        candidates=[p.parent for p in (ROOT/'results').glob('**/case.json')]
    if not candidates:raise SystemExit('No DD6 run found. Specify --run /path/to/results/run.')
    return max(candidates,key=lambda p:(p/'case.json').stat().st_mtime)

def read_history(run):
    path=run/'history.json'
    try:
        rows=json.loads(path.read_text())
        return rows if isinstance(rows,list) else []
    except (OSError,ValueError):return []

def create_plot(plt,named=False):
    fig,axes=plt.subplots(3,4,figsize=(18,11),layout='constrained') if named else plt.subplots(2,5,figsize=(19,8.2),layout='constrained')
    fig.canvas.manager.set_window_title('NodalS | serial AMG10 live convergence')
    return fig,axes.ravel()

def draw(fig,axes,rows,run):
    specs=[
      ('Absolute nonlinear residuals','Algebraic L2 norm',True,[('nonlinear_mom_abs','Momentum'),('nonlinear_cont_abs','Continuity')]),
      ('Relative nonlinear residuals','Norm / first residual',True,[('nonlinear_mom','Momentum'),('nonlinear_cont','Continuity')]),
      ('AMG setup and iteration time','Seconds',False,[('production_seconds','Production'),('amg_build_seconds','AMG rebuild'),('amg_reuse_seconds','AMG reuse')]),
      ('Relative frozen linear residuals','Norm / initial linear norm',True,[('full_momentum_predictor_relative','Momentum MCGS'),('pressure_true_rtol','Schur PCG'),('k_true_rtol','k'),('tau_true_rtol','omega')]),
      ('Wall friction (model shear)','Mean u_tau² [m²/s²]',False,[('wall_model_shear_kinematic','Area-weighted wall shear / density')]),
      ('Pressure drop','Kinematic Δp [m²/s²]',False,[('dp','Inlet minus outlet')]),
      ('Mass balance','Flux error [%]',False,[('outlet_flux_error_pct','Outlet vs inlet')]),
      ('Outer field changes','Relative change',True,[('flow_change','Flow'),('k_change','k'),('tau_change','omega')]),
      ('Ahmed drag','CD',False,[('cd_reaction','Reaction'),('cd_direct','Direct'),('cd_galerkin','No stabilization')]),
      ('Ahmed lift','CL',False,[('cl_reaction','Reaction'),('cl_direct','Direct'),('cl_galerkin','No stabilization')]),
    ]
    # New named-patch histories use dynamic series; legacy Ahmed plots remain intact.
    ports=sorted({name for r in rows for name in r.get('ports',{})})
    patches=sorted({name for r in rows for name in r.get('wall_patches',{})})
    if len(axes)==12:
        flat=[]
        for row in rows:
            r=dict(row)
            for name,d in row.get('ports',{}).items():
                r['port_pressure:'+name]=d['pressure_Pa']
                r['port_flow:'+name]=d['flow_m3_s']
            for name,d in row.get('wall_patches',{}).items():
                for j,axis in enumerate('xyz'):
                    r['patch_force:'+name+':'+axis]=(d['reaction_plus_shear_N'] if 'reaction_plus_shear_N' in d else d['direct_plus_shear_N'])[j]
                r['patch_shear:'+name]=d['mean_wall_shear_Pa']
            flat.append(r)
        rows=flat
        specs[8:]=[
            ('Port pressures','Pressure [Pa]',False,[('port_pressure:'+p,p) for p in ports]),
            ('Port flow rates (outward positive)','Flow [m³/s]',False,[('port_flow:'+p,p) for p in ports]),
            ('Wall shear by patch','Mean wall shear [Pa]',False,[('patch_shear:'+p,p) for p in patches]),
            ('Wall forces (fluid on wall)','Force [N]',False,[('patch_force:'+p+':'+a,p+' F'+a) for p in patches for a in 'xyz']),
        ]
    for ax,(title,ylabel,log,curves) in zip(axes,specs):
        ax.clear();ax.set_title(title,fontsize=11);ax.set_xlabel('Outer iteration');ax.set_ylabel(ylabel);ax.grid(alpha=.24)
        if log:ax.set_yscale('log')
        present=False;zero=False
        for key,label in curves:
            xy=[]
            for r in rows:
                try:x,y=float(r['it']),float(r[key])
                except (KeyError,TypeError,ValueError):continue
                if not math.isfinite(x) or not math.isfinite(y):continue
                if log and y<0:continue
                if log and y==0:zero=True;continue
                xy.append((x,y))
            if xy:
                x,y=zip(*xy);ax.plot(x,y,marker='.' if len(x)<150 else None,linewidth=1.3,label=label);present=True
        if present:ax.legend(fontsize=8,loc='best')
        else:ax.text(.5,.5,'Waiting for data' if not rows else 'Not recorded in this run',ha='center',va='center',transform=ax.transAxes,fontsize=9)
        if zero:ax.text(.02,.02,'Exact zeros omitted on log scale',transform=ax.transAxes,fontsize=7)
        if title=='Ahmed drag':ax.axhline(next((r['reference_cd'] for r in reversed(rows) if 'reference_cd' in r),.299),color='gray',linestyle='--',linewidth=.8)
        if title=='Ahmed lift':ax.axhline(next((r['reference_cl'] for r in reversed(rows) if 'reference_cl' in r),.345),color='gray',linestyle='--',linewidth=.8)
        if title=='Mass balance':ax.axhline(0,color='gray',linewidth=.8)
        if title.startswith('Wall friction') and rows:
            v=next((r.get('wall_model_cf') for r in reversed(rows) if r.get('wall_model_cf') is not None),None)
            if v is not None:ax.text(.02,.98,f'Latest Cf = {v:.5g}',transform=ax.transAxes,va='top',fontsize=9)
    last=rows[-1] if rows else {};status='waiting for first report' if not rows else f'iteration {last.get("it")}  |  y+ {last.get("yp",float("nan")):.3g}'
    try:
        result=json.loads((run/'result.json').read_text());status+=f'  |  finished, converged={result.get("converged")}'
        if result.get('stop_reason'):status+='  |  '+str(result['stop_reason'])
    except (OSError,ValueError):pass
    fig.suptitle(f'NodalS serial AMG10 — {run.name}\n{status}',fontsize=13)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path);p.add_argument('--case',type=Path);p.add_argument('--interval',type=float,default=2);p.add_argument('--snapshot',type=Path);a=p.parse_args()
    if not math.isfinite(a.interval) or a.interval<.2:p.error('--interval must be >= 0.2 s')
    run=(a.run or select_run(a.case)).resolve()
    if not run.is_dir():p.error(f'Run directory does not exist: {run}')
    import matplotlib
    if a.snapshot:matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    named='boundaries' in json.loads((run/'case.json').read_text()) if (run/'case.json').is_file() else False
    fig,axes=create_plot(plt,named)
    draw(fig,axes,read_history(run),run)
    if a.snapshot:
        a.snapshot.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.snapshot,dpi=150);print(a.snapshot);return
    if 'agg'==matplotlib.get_backend().lower():raise RuntimeError('No interactive Matplotlib backend. Install Tk/Qt or use --snapshot.')
    timer=fig.canvas.new_timer(interval=int(1000*a.interval))
    signature=None
    def refresh():
        nonlocal signature
        sig=tuple((run/name).stat().st_mtime_ns if (run/name).exists() else 0 for name in ('history.json','result.json'))
        if sig!=signature:
            draw(fig,axes,read_history(run),run);fig.canvas.draw_idle();signature=sig
    timer.add_callback(refresh);timer.start();fig.canvas.mpl_connect('close_event',lambda event:timer.stop());plt.show()
if __name__=='__main__':main()
