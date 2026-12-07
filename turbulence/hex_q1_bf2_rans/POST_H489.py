#!/usr/bin/env python3
"""Native H485 postprocess on refined mesh plus same-case resolution overlay."""
import argparse,csv,subprocess,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path);p.add_argument('--iteration',type=int);a=p.parse_args()
def checkpoints(r):return sorted([p for p in (r/'checkpoints').glob('it_*') if p.name[3:].isdigit() and int(p.name[3:])>0 and (p/'solution.txt').is_file() and (p/'FLOW_VERTEX.vtu').is_file()],key=lambda p:int(p.name[3:]))
if a.run:r=a.run.resolve()
else:
 runs=[p for p in (R/'results_h447').glob('H489_SUDO90_Y50_TAU_DEVELOPED_*') if checkpoints(p)]
 if not runs:raise SystemExit('No completed nonzero H489 checkpoint yet.')
 r=max(runs,key=lambda p:checkpoints(p)[-1].stat().st_mtime)
cs=checkpoints(r);ck=cs[-1] if a.iteration is None and cs else next((p for p in cs if int(p.name[3:])==a.iteration),None)
if ck is None:raise SystemExit('Requested checkpoint missing.')
it=int(ck.name[3:]);subprocess.run([sys.executable,str(R/'POST_H485.py'),str(r),'--iteration',str(it)],check=True)
out=r/'sudo_post'/f'it_{it:04d}';ref=R/'reference/sudo';ex=np.loadtxt(ref/'sudo1998_fig9.csv',delimiter=',',skiprows=1);kim=np.loadtxt(ref/'kim2014_fig17_rng.csv',delimiter=',',skiprows=1)
curves=[]
def add(label,file,source):
 d=np.genfromtxt(file,delimiter=',',names=True);x=d['s_over_D'];v=d['Is'];v0=float(np.interp(0,x,v));assert v0>0 and np.isfinite(v).all();curves.append((label,x,v,v/v0,str(source)))
add('NodalS 104k hex k-tau',out/'sections.csv',ck)
base=Path((R/'H489_BASELINE.txt').read_text().strip()) if (R/'H489_BASELINE.txt').exists() else R/'results_h447/H485_SUDO90_Y50_TAU_DEVELOPED_20261206_174516_240981'
# Use the exact coarse baseline already compared against OpenFOAM, iteration 50 when available.
bp=base/'sudo_post/it_0050/sections.csv'
if not bp.exists():
 bc=checkpoints(base)
 if bc:
  b=next((p for p in bc if int(p.name[3:])==50),bc[-1]);bi=int(b.name[3:]);subprocess.run([sys.executable,str(R/'POST_H485.py'),str(base),'--iteration',str(bi)],check=True);bp=base/'sudo_post'/f'it_{bi:04d}'/'sections.csv'
if bp.exists():add('NodalS 37k hex k-tau',bp,bp)
else:print('Coarse comparison unavailable:',base)
for label,folder in [('OpenFOAM RNG 37k','OF488_runs/SUDO90_RNG_20261206_193253_187724'),('OpenFOAM SST 37k','OF487_runs/SUDO90_SST_20261206_175923_199604')]:
 f=R/folder/'sudo_post/time_500/sections.csv'
 if f.exists():add(label,f,f)
 else:print('Optional overlay unavailable:',f)
# Earlier tet export (if available); only actual numerical curves, never reconstructed from a fit.
tet=Path.home()/'Downloads/NODALS_TAU_RE1M/COMPARE_TAU_OMEGA_INLETS/intensity_curves.csv'
if tet.exists():
 rows=[q for q in csv.DictReader(tet.open()) if q['curve']=='NodalS k-tau SST'];xy=sorted((float(q['s_over_D']),float(q['Is'])) for q in rows)
 if xy:
  x,v=np.array(xy).T;v0=np.interp(0,x,v)
  if v0>0:curves.append(('NodalS 129.6k tet k-tau',x,v,v/v0,str(tet)))
x,v=ex.T;v0=float(np.interp(0,x,v));curves.append(('Sudo experiment',x,v,v/v0,str(ref/'sudo1998_fig9.csv')));curves.append(('Kim published RNG',kim[:,0],None,kim[:,1],str(ref/'kim2014_fig17_rng.csv')))
match=np.array([1.,2.,5.,10.]);dense=np.arange(1,12.001,.5);rows=[]
for label,x,v,n,src in curves:
 yy=np.interp(match,x,n);b,c=np.polyfit(match,np.log(yy),1);rows.append([label,'' if v is None else np.interp(0,x,v),-b,np.exp(c),np.interp(10,x,n),np.sqrt(np.mean((yy-np.interp(match,ex[:,0],ex[:,1]/v0))**2)),'' if v is None else np.sqrt(np.mean((np.interp(match,x,v)-np.interp(match,ex[:,0],ex[:,1]))**2)),src])
with (out/'MESH_COMPARISON.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['curve','Is0','beta_matched','C_matched','I10_over_I0','RMSE_normalized','RMSE_absolute','source']);w.writerows(rows)
print((out/'MESH_COMPARISON.csv').read_text())
for name,norm,decay in [('MESH_COMPARE_ABSOLUTE',False,False),('MESH_COMPARE_NORMALIZED',True,False),('MESH_COMPARE_DECAY',True,True)]:
 fig,ax=plt.subplots(figsize=(11,6.5));
 for (label,x,v,n,src),row in zip(curves,rows):
  if not norm and v is None:continue
  args={'label':f'{label} (β={row[2]:.4f})','linewidth':2 if label.startswith('NodalS 104') else 1.5}
  if label=='Sudo experiment':args.update(marker='o',markerfacecolor='none',color='black')
  if label.startswith('Kim'):args.update(linestyle='--')
  line,=ax.plot(x,n if norm else v,**args)
  if decay:
   xx=np.linspace(1,10,100);ax.plot(xx,row[3]*np.exp(-row[2]*xx),':',color=line.get_color())
 if decay:ax.set_xlim(0,12)
 else:ax.axvspan(-np.pi,0,color='gray',alpha=.12);ax.set_xlim(-np.pi-5,15)
 ax.set(xlabel='Distance from bend exit, s/D',ylabel='Is / Is(exit)' if norm else 'Absolute Is',title='Sudo 90° bend | Re=60,000 | cross-sectional mesh refinement',ylim=(0,None));ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180);plt.close(fig)
print('MESH COMPARISON OUTPUT',out)
