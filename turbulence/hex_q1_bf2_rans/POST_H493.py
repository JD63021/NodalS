#!/usr/bin/env python3
"""Overlay each completed stage against digitized Choi data, plus stage history."""
from pathlib import Path
import argparse,configparser,csv,subprocess,sys,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('run',nargs='?');a=p.parse_args()
runs=[Path(a.run).resolve()] if a.run else sorted((root/'results_h447').glob('H493_CHOI180_SUPG_SCHEDULE_*'),key=lambda p:p.stat().st_mtime,reverse=True)
for run in runs:
 done=[it for it in (25,50,75,100,125) if (run/'checkpoints'/f'it_{it}'/'FLOW_VERTEX.vtu').is_file()]
 if done:break
else:raise SystemExit('No completed H493 stage checkpoint yet')
c=configparser.ConfigParser();c.read(run/'CASE_AT_LAUNCH.case');scales=[float(x) for x in c['pcd']['supg_tau_schedule'].split(',')];pspg=float(c['pcd'].get('pspg_tau_scale',1))
ref=np.loadtxt(root/'reference/choi_azore_digitized.csv',delimiter=',',skiprows=1)
out=run/'schedule_post';out.mkdir(exist_ok=True)
fig,axs=plt.subplots(2,3,figsize=(15,9),sharex=True,sharey=True);rows=[]
with (run/'physical_history.csv').open() as f:hist={int(r['iteration']):r for r in csv.DictReader(f) if r.get('iteration','').isdigit() and r.get('change')}
for it in done:
 folder=run/'choi_post'/f'it_{it:04d}'
 if not (folder/'profiles.csv').is_file() or not (folder/'comparison_metrics.csv').is_file():subprocess.run([sys.executable,str(root/'POST_H491.py'),str(run),'--iteration',str(it)],check=True)
 v=np.loadtxt(folder/'profiles.csv',delimiter=',',skiprows=1);m=np.loadtxt(folder/'comparison_metrics.csv',delimiter=',',skiprows=1);scale=scales[it//25-1];h=hist[it];err=np.sqrt(np.mean(m[:,2]**2));rows.append([it//25,it,scale,pspg,err,100*err/11.92905948,*[float(h[k]) for k in ('momentum','continuity','k','omega_or_tau','change','delta_p')],*m[:,3]])
 for angle,ax in zip((0,45,90,135,180),axs.flat):
  v0=v[v[:,0]==angle];ax.plot(v0[:,1],v0[:,2],label=f'it {it} | SUPG {scale:g}')
for angle,ax in zip((0,45,90,135,180),axs.flat):
 v=ref[ref[:,0]==angle];ax.plot(v[:,1],v[:,2],'ko',mfc='none',label='Choi (digitized)');ax.set(title=f'{angle}°',xlabel='e (mm), inner → outer',ylabel='Streamwise velocity (m/s)');ax.grid(alpha=.25)
axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center');fig.suptitle(f'Choi | SUPG continuation, PSPG fixed at {pspg:g}');fig.tight_layout();fig.savefig(out/'CHOI_SCHEDULE_PROFILES.png',dpi=180);plt.close(fig)
header=['stage','iteration','supg_scale','pspg_scale','pooled_RMSE_m_s','pooled_RMSE_pct_Ub','momentum','continuity','k','tau','change','dp_over_Ub2',*[f'RMSE_pct_Ub_{angle}deg' for angle in (0,45,90,135,180)]]
with (out/'STAGE_SUMMARY.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
print(','.join(header));print(*[','.join(map(str,r)) for r in rows],sep='\n')
for l in (run/'run.log').read_text().splitlines():
 if l.startswith(('H493_STAGE_END','H493_STAGE_BEGIN','H493_SWITCH_RESIDUAL','H44_COUPLED')):print(l)
subprocess.run([sys.executable,str(root/'LIVE_H493.py'),str(run),'--save'],check=True)
print('OUTPUT',out)
