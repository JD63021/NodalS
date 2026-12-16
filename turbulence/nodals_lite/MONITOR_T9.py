#!/usr/bin/env python3
"""Read atomic SST histories and T9 thermal history; never modify solver data."""
import argparse,json,math
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None

def flow_history(run,name):
    # thermal-only run can reference earlier completed flow directories.
    paths=read(run/'flow_runs.json')
    if isinstance(paths,list) and len(paths)==2:
        d=Path(paths[0 if name=='hot' else 1]);h=read(d/'history.json')
        if isinstance(h,list):return h
    for d in sorted(run.glob(name+'_flow_*'),reverse=True):
        h=read(d/'history.json')
        if isinstance(h,list):return h
    return []

def thermal_history(run):
    h=read(run/'thermal_history.json')
    if isinstance(h,list):return h
    for name in ('result.json','thermal_result.json'):
        d=read(run/name)
        if isinstance(d,dict) and isinstance(d.get('history'),list):return d['history']
    return []

def points(h,x,y,positive=False):
    a=[];b=[]
    for r in h:
        if not isinstance(r,dict):continue
        try:i=float(r[x]);v=float(r[y])
        except (KeyError,TypeError,ValueError):continue
        if math.isfinite(i) and math.isfinite(v) and (not positive or v>0):a.append(i);b.append(v)
    return a,b

def plot_series(ax,h,x,y,label,log=True,**kw):
    a,b=points(h,x,y,log)
    if a:ax.plot(a,b,label=label,**kw)

def draw(fig,axes,run):
    hot,cold=flow_history(run,'hot'),flow_history(run,'cold');th=thermal_history(run)
    for ax,h,name in zip(axes[:2],(hot,cold),('HOT','COLD')):
        ax.clear();ax.set_title(name+' — outer and inner residuals');ax.set_yscale('log');ax.set_xlabel('SIMPLE outer iteration');ax.set_ylabel('Relative residual')
        for key,label,style in [('nonlinear_mom','Momentum (global)','-'),('nonlinear_cont','Continuity (global)','-'),('pressure_true_rtol','Pressure (inner)','--'),('k_true_rtol','k (inner)','--'),('tau_true_rtol','tau (inner)','--')]:plot_series(ax,h,'it',key,label,linestyle=style,linewidth=1.3)
        if h:ax.text(.98,.98,f"Iteration {h[-1].get('it','?')}",ha='right',va='top',transform=ax.transAxes)
        else:ax.text(.5,.5,'Waiting for flow history…',ha='center',transform=ax.transAxes)
        ax.grid(True,which='both',alpha=.25)
        if ax.lines:ax.legend(fontsize=8,loc='best')
    ax=axes[2];ax.clear();ax.set_title('Pressure drop — both fluid regions');ax.set_xlabel('SIMPLE outer iteration');ax.set_ylabel('Kinematic pressure drop (m²/s²)')
    plot_series(ax,hot,'it','dp','Hot',log=False);plot_series(ax,cold,'it','dp','Cold',log=False);ax.grid(alpha=.3)
    if ax.lines:ax.legend()
    else:ax.text(.5,.5,'Waiting for pressure diagnostics…',ha='center',transform=ax.transAxes)
    ax=axes[3];ax.clear();ax.set_title('Global thermal solve');ax.set_xlabel('Thermal correction');ax.set_ylabel('Relative residual');ax.set_yscale('log');plot_series(ax,th,'update','global_rel','Global');plot_series(ax,th,'update','inner_rel','Inner (scaled)',linestyle='--');ax.grid(True,which='both',alpha=.25)
    if ax.lines:ax.legend()
    else:ax.text(.5,.5,'Thermal solve starts after both flows',ha='center',transform=ax.transAxes)
    result=read(run/'result.json');status=('PASS' if result.get('pass') else 'REVIEW') if isinstance(result,dict) else ('Thermal stage' if th else 'Flow stage')
    fig.suptitle(f'T9 double-pipe exchanger | {status}\n{run.name}',fontsize=12)

def main():
    p=argparse.ArgumentParser();p.add_argument('case',nargs='?',default='cases/thermal_T9_double_pipe.case');p.add_argument('--run');p.add_argument('--interval',type=float,default=2.);p.add_argument('--snapshot',help='save current plot to a PNG instead of opening GUI');a=p.parse_args()
    if a.run:run=Path(a.run).resolve()
    else:
        c=json.loads(Path(a.case).read_text());q=Path(c['output']);runs=[r for r in q.parent.glob(q.name+'_*') if r.is_dir()];
        if not runs:raise SystemExit('No T9 run directory yet. Start RUN_T9.sh first.')
        run=max(runs,key=lambda r:r.stat().st_mtime).resolve()
    if not run.is_dir():raise SystemExit('Missing run directory: '+str(run))
    fig,grid=plt.subplots(2,2,figsize=(12,8),layout='constrained');axes=list(grid.flat);draw(fig,axes,run)
    if a.snapshot:fig.savefig(a.snapshot,dpi=150);return
    if 'agg'==plt.get_backend().lower():raise SystemExit('No interactive matplotlib backend; use desktop terminal or --snapshot.')
    animation=FuncAnimation(fig,lambda _:draw(fig,axes,run),interval=max(200,int(a.interval*1000)),cache_frame_data=False)
    plt.show()
if __name__=='__main__':main()
