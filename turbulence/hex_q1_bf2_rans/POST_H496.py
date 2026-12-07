#!/usr/bin/env python3
"""Native Sudo checkpoint plots plus overlays of actual saved prior curves."""
import argparse,csv,subprocess,sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path);p.add_argument('--iteration',type=int);a=p.parse_args()
def checkpoints(r):return sorted([p for p in (r/'checkpoints').glob('it_*') if p.name[3:].isdigit() and int(p.name[3:])>0 and (p/'solution.txt').is_file() and (p/'FLOW_VERTEX.vtu').is_file()],key=lambda p:int(p.name[3:]))
r=a.run.resolve() if a.run else max((r for r in (R/'results_h447').glob('H496_SUDO90_Y50_TAU_ZS_Q1_*') if checkpoints(r)),key=lambda r:checkpoints(r)[-1].stat().st_mtime,default=None)
if r is None:raise SystemExit('No completed H496 checkpoint.')
ck=checkpoints(r)[-1] if a.iteration is None else next((x for x in checkpoints(r) if int(x.name[3:])==a.iteration),None)
if ck is None:raise SystemExit('Checkpoint unavailable.')
it=int(ck.name[3:]);subprocess.run([sys.executable,str(R/'POST_H485.py'),str(r),'--iteration',str(it)],check=True)
out=r/'sudo_post'/f'it_{it:04d}';ref=R/'reference/sudo';ex=np.loadtxt(ref/'sudo1998_fig9.csv',delimiter=',',skiprows=1);kim=np.loadtxt(ref/'kim2014_fig17_rng.csv',delimiter=',',skiprows=1);ex0=float(np.interp(0,*ex.T));curves=[];missing=[]
def add(label,x,v,src,n=None):
 x=np.asarray(x);v=None if v is None else np.asarray(v);n=np.asarray(n) if v is None else v/np.interp(0,x,v)
 assert np.all(np.diff(x)>0) and np.isfinite(n).all() and (v is None or np.interp(0,x,v)>0),label
 curves.append((label,x,v,n,str(src)))
def file(label,f):
 if not f.is_file():missing.append(str(f));return
 d=np.genfromtxt(f,delimiter=',',names=True);add(label,d['s_over_D'],d['Is'],f)
identity=json.loads((r/'DEVELOPED_INLET_ID.json').read_text());cells=identity['parent_quads']*116
file(f'H496 k-tau ZS mapped Q1 ({cells/1000:g}k hex)',out/'sections.csv')
for label,path in [('OF12 RNG 152k ZS central','OF495_runs/SUDO90_RNG_zs_power_central_20261207_133947_341236/sudo_post/time_500/sections.csv'),('NodalS 37k mapped developed k-tau','results_h447/H485_SUDO90_Y50_TAU_DEVELOPED_20261206_174516_240981/sudo_post/it_0050/sections.csv'),('NodalS 37k mapped P1 k-tau','results_h447/H485_SUDO90_Y50_TAU_20261206_170042_372789/sudo_post/it_0050/sections.csv'),('NodalS 37k mapped P1 k-omega','results_h447/H485_SUDO90_Y50_OMEGA_20261206_165100_150085/sudo_post/it_0075/sections.csv'),('NodalS 104k developed k-tau','results_h447/H489_SUDO90_Y50_TAU_DEVELOPED_20261206_204811_000675/sudo_post/it_0075/sections.csv'),('OF12 RNG 37k developed','OF488_runs/SUDO90_RNG_20261206_193253_187724/sudo_post/time_500/sections.csv'),('OF12 SST 37k developed','OF487_runs/SUDO90_SST_20261206_175923_199604/sudo_post/time_500/sections.csv')]:file(label,R/path)
tet=Path.home()/'Downloads/NODALS_TAU_RE1M/COMPARE_TAU_OMEGA_INLETS/intensity_curves.csv'
if tet.is_file():
 data=list(csv.DictReader(tet.open()))
 for mod in ('k-tau','k-omega'):
  group=[z for z in data if z['curve'].startswith('NodalS') and mod in z['curve']]
  if group:
   i=max(int(z['iteration']) for z in group);x,v=np.array(sorted((float(z['s_over_D']),float(z['Is'])) for z in group if int(z['iteration'])==i)).T;add(f'NodalS tet {mod}',x,v,tet)
else:missing.append(str(tet))
add('Sudo experiment',ex[:,0],ex[:,1],ref/'sudo1998_fig9.csv');add('Kim published RNG',kim[:,0],None,ref/'kim2014_fig17_rng.csv',kim[:,1]);match=np.array([1,2,5,10.]);stats=[]
for label,x,v,n,src in curves:
 y=np.interp(match,x,n);b,c=np.polyfit(match,np.log(y),1);stats.append((label,'' if v is None else np.interp(0,x,v),-b,np.exp(c),np.interp(10,x,n),np.sqrt(np.mean((y-np.interp(match,ex[:,0],ex[:,1]/ex0))**2)),'' if v is None else np.sqrt(np.mean((np.interp(match,x,v)-np.interp(match,ex[:,0],ex[:,1]))**2)),src))
with (out/'ZS_COMPARISON.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['curve','Is0','beta_matched','C_matched','I10_over_I0','RMSE_normalized','RMSE_absolute','source']);w.writerows(stats)
for norm,decay,name in [(False,False,'ZS_COMPARE_ABSOLUTE'),(True,False,'ZS_COMPARE_NORMALIZED'),(True,True,'ZS_COMPARE_DECAY')]:
 fig,ax=plt.subplots(figsize=(12,7))
 for (label,x,v,n,src),row in zip(curves,stats):
  if not norm and v is None:continue
  kw=dict(lw=2.5 if label.startswith('H496') else 1.4,label=f'{label} (β={row[2]:.4f})')
  if label=='Sudo experiment':kw.update(marker='o',markerfacecolor='none',color='black')
  if label=='Kim published RNG':kw.update(ls='--')
  line,=ax.plot(x,n if norm else v,**kw)
  if decay:
   z=np.linspace(1,10,100);ax.plot(z,row[3]*np.exp(-row[2]*z),':',color=line.get_color())
 if decay:ax.set_xlim(0,12)
 else:ax.axvspan(-np.pi,0,color='gray',alpha=.1);ax.set_xlim(-np.pi-5,15)
 ax.set(xlabel='Distance from bend exit, s/D',ylabel='I_s / I_s(exit)' if norm else 'Absolute I_s',title='Sudo 90° bend — Zagarola–Smits-inspired mapped Q1 inlet',ylim=(0,None));ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180);plt.close(fig)
print((out/'ZS_COMPARISON.csv').read_text());print('Missing optional curves:',*missing,sep='\n');print('INLET ID',json.dumps(identity,indent=2));print('OUTPUT',out)
