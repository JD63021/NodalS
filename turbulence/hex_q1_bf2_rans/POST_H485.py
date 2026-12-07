#!/usr/bin/env python3
"""Sudo bend validation, including completed checkpoints of a live run."""
import argparse, configparser, csv, json, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('run',nargs='?',default='TAU');p.add_argument('--iteration',type=int);p.add_argument('--of-exit',type=float,default=None,help='Optional independently verified absolute Kim CFD exit intensity; otherwise only normalized CFD curve');a=p.parse_args()
if a.run.upper() in ('TAU','OMEGA','LATEST','TAU_ANALYTIC','OMEGA_ANALYTIC'):
 prefix='H485_SUDO90_Y50_' if a.run.upper()=='LATEST' else 'H485_SUDO90_Y50_'+a.run.upper()+'_'
 runs=[r for r in (ROOT/'results_h447').glob(prefix+'*') if (r/'CASE_AT_LAUNCH.case').is_file() and ('_ANALYTIC_' not in r.name or a.run.upper().endswith('ANALYTIC') or a.run.upper()=='LATEST')]
 if not runs:raise SystemExit('No matching Sudo run.')
 run=max(runs,key=lambda r:(r/'CASE_AT_LAUNCH.case').stat().st_mtime)
else:run=Path(a.run).resolve()
c=configparser.ConfigParser();c.read(run/'CASE_AT_LAUNCH.case');s=c['pcd'];m=np.load((ROOT/s['mesh']).with_suffix('.npz'));xy=m['section'];q=m['quad'];cent=m['centers'];th=m['theta'];up=int(m['up']);bend=int(m['bend']);ex=up+bend;N=len(xy);ns=len(th);Rc=float(s['bend_radius']);ub=float(s['inlet_bulk_velocity']);D=1.
z=np.r_[cent[:up+1,0]-Rc*np.pi/2,Rc*(th[up+1:ex+1]-np.pi/2),cent[ex+1:,1]-Rc]/D;z[ex]=0.
T=np.c_[np.cos(th),np.sin(th),np.zeros(ns)]; E=np.c_[np.sin(th),-np.cos(th),np.zeros(ns)]
g,w=np.polynomial.legendre.leggauss(3);sign=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]);rules=[];X=xy[q]
for i in range(3):
 for j in range(3):
  f=1+sign*[g[i],g[j]];h=f.prod(1)/4;der=np.c_[sign[:,0]*f[:,1],sign[:,1]*f[:,0]]/4;wt=np.linalg.det(np.einsum('eid,ia->eda',X,der))*w[i]*w[j];assert np.all(wt>0);rules.append((h,wt))
area=sum(wt.sum() for h,wt in rules)
cks=sorted([r for r in (run/'checkpoints').glob('it_*') if r.name[3:].isdigit() and (r/'solution.txt').is_file() and (r/'FLOW_VERTEX.vtu').is_file()],key=lambda r:int(r.name[3:]));
if not cks:raise SystemExit('No completed checkpoint yet.')
ck=cks[-1] if a.iteration is None else next((r for r in cks if int(r.name[3:])==a.iteration),None)
if ck is None:raise SystemExit('Requested checkpoint missing.')
it=int(ck.name[3:]);out=run/'sudo_post'/f'it_{it:04d}';out.mkdir(parents=True,exist_ok=True)
ref=ROOT/'reference/sudo';exp=np.loadtxt(ref/'sudo1998_fig9.csv',delimiter=',',skiprows=1);of=np.loadtxt(ref/'kim2014_fig17_rng.csv',delimiter=',',skiprows=1);ex0=exp[exp[:,0]==0,1].item();en=exp[:,1]/ex0;match=np.array([1.,2.,5.,10.]);dense=np.arange(1,12.001,.5)
def calc(ck):
 a=np.loadtxt(ck/'solution.txt').ravel();assert a.size==4*ns*N,(a.size,4*ns*N);v=a[:3*ns*N].reshape(3,ns,N).transpose(1,2,0);pressure=a[3*ns*N:].reshape(ns,N);I=np.zeros(ns);Q=np.zeros(ns);P=np.zeros(ns);us=np.einsum('smd,sd->sm',v,T);un=np.einsum('smd,sd->sm',v,E)
 for h,wt in rules:
  u=np.einsum('i,sei->se',h,us[:,q]);n=np.einsum('i,sei->se',h,un[:,q]);b=np.einsum('i,sei->se',h,v[:,:,2][:,q]);pp=np.einsum('i,sei->se',h,pressure[:,q]);I+=(n*n+b*b)@wt;Q+=u@wt;P+=pp@wt
 return v,us,I/(area*ub**2),Q/(area*ub),P/area

def fit(x,y,grid=match):
 if grid.min()<x.min()-1e-9 or grid.max()>x.max()+1e-9:return (float('nan'),)*4
 v=np.interp(grid,x,y)
 if np.any(v<=0):return (float('nan'),)*4
 lv=np.log(v);slope,b=np.polyfit(grid,lv,1);pred=b+slope*grid;return -slope,np.exp(b),1-np.sum((lv-pred)**2)/max(np.sum((lv-lv.mean())**2),1e-300),-np.dot(grid,lv)/np.dot(grid,grid)
def stats(label,x,n,I0=None):
 b,C,r2,ba=fit(x,n);return dict(curve=label,Is0=I0,beta_matched=b,C_matched=C,R2_log=r2,beta_anchored=ba,I10_over_I0=float(np.interp(10,x,n)),RMSE_normalized_vs_Sudo=float(np.sqrt(np.mean((np.interp(match,x,n)-np.interp(match,exp[:,0],en))**2))))
v,us,I,Q,P=calc(ck);I0=I[ex];norm=I/I0 if I0>1e-25 else np.full_like(I,np.nan);region=np.arange(up,ex+1);peak=region[np.argmax(I[region])];label=f'NodalS hex {s["model"]} it={it}';st=stats(label,z,norm,float(I0));st.update(Is_peak=float(I[peak]),peak_angle_deg=float(np.degrees(th[peak])),beta_dense_1_12D=fit(z,norm,dense)[0],beta_dense_anchored=fit(z,norm,dense)[3],RMSE_absolute_matched=float(np.sqrt(np.mean((np.interp(match,z,I)-np.interp(match,exp[:,0],exp[:,1]))**2))),dp=float(P[0]-P[-1]));rows=[st,stats('Sudo 1998 Fig.9',exp[:,0],en,float(ex0)),stats('Kim 2014 Fig.17 RNG k-epsilon',of[:,0],of[:,1],a.of_exit)]
keys=list(dict.fromkeys(k for r in rows for k in r));
with (out/'matched_fits.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)
print('RUN',run,'CHECKPOINT',it,'AREA/D²',area,flush=True);print((out/'matched_fits.csv').read_text());print('Sudo absolute exit intensity =',ex0,'; Kim absolute exit intensity not verified' if a.of_exit is None else f'; Kim absolute exit intensity supplied = {a.of_exit}');print('Section flow range / prescribed Q:',Q.min(),Q.max())
np.savetxt(out/'sections.csv',np.c_[z,np.degrees(th),I,norm,Q,P],delimiter=',',header='s_over_D,angle_deg,Is,Is_over_Is0,Q_over_target,p_over_Ub2',comments='')
for name,normalized,decay in [('FULL_PATH_ABSOLUTE',False,False),('FULL_PATH_NORMALIZED',True,False),('DECAY_NORMALIZED',True,True)]:
 fig,ax=plt.subplots(figsize=(10,6));ax.plot(z,norm if normalized else I,label=label);ax.plot(exp[:,0],en if normalized else exp[:,1],'ko-',mfc='none',label='Sudo experiment (digitized)');
 if normalized:ax.plot(of[:,0],of[:,1],'--',label='Kim / OpenFOAM RNG k-epsilon (digitized)')
 elif a.of_exit is not None:ax.plot(of[:,0],a.of_exit*of[:,1],'--',label='Kim normalized curve × supplied exit intensity')
 if decay:
  xf=np.linspace(1,10,150)
  for row in rows:ax.plot(xf,row['C_matched']*np.exp(-row['beta_matched']*xf),':',label=f"{row['curve']}: beta={row['beta_matched']:.4f}")
  ax.set_xlim(0,14)
 else:ax.axvspan(-Rc*np.pi/2,0,alpha=.1,color='gray');ax.set_xlim(-Rc*np.pi/2-5,15)
 ax.set(xlabel='Centreline distance from bend exit, s/D',ylabel='Is / Is(exit)' if normalized else 'Absolute Is',title='Sudo 90° bend, Re=60,000, Rc/D=2');ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180);plt.close(fig)
# Exact section diameter edges: Q1 piecewise-linear trace on symmetry axes.
refs=list(csv.DictReader((ref/'external_profiles.csv').open()));refs.extend(dict(station='phi90_horizontal',curve='Sudo experiment',coordinate_over_D=str(x),U_over_Ub=str(y)) for x,y in np.loadtxt(ref/'SUDO90_EXPERIMENT_PHI90.csv',delimiter=',',skiprows=1));stations=[('phi90_horizontal',0.,False)]+[(f'downstream_{d}D_vertical',float(d),True) for d in (1,3,5,7,10)];fig,axs=plt.subplots(2,3,figsize=(15,8));pr=[]
for ax,(station,d,vertical) in zip(axs.flat,stations):
 j=int(np.argmin(abs(z-d)));assert abs(z[j]-d)<1e-8
 mask=np.abs(xy[:,0] if vertical else xy[:,1])<1e-10;coord=xy[mask,1] if vertical else -xy[mask,0];order=np.argsort(coord);xx=coord[order];uu=us[j,mask][order]/ub;ax.plot(xx,uu,label=label)
 groups={}
 for r in refs:
  if r['station']==station and ('Sudo experiment' in r['curve'] or 'OpenFOAM' in r['curve']):groups.setdefault(r['curve'],[]).append((float(r['coordinate_over_D']),float(r['U_over_Ub'])))
 for name,pts in groups.items():
  x,y=np.array(sorted(pts)).T;ax.plot(x,y,'o-' if 'Sudo experiment' in name else '--',label=name,ms=3);valid=(x>=xx.min())&(x<=xx.max());rm=float(np.sqrt(np.mean((np.interp(x[valid],xx,uu)-y[valid])**2))) if valid.any() else float('nan');pr.append((station,name,rm))
 ax.set(xlabel='z/D' if vertical else 'r/D (inner to outer)',ylabel='Streamwise U/Ub',title=f'{d:g}D downstream' if vertical else '90° exit');ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(out/'VELOCITY_PROFILES.png',dpi=180);plt.close(fig)
with (out/'profile_rmse.csv').open('w',newline='') as f:wr=csv.writer(f);wr.writerow(['station','reference','RMSE_over_Ub']);wr.writerows(pr)
# Convergence history for all checkpoints through requested iteration.
with (out/'decay_history.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['iteration','Is_exit','Is_peak','peak_angle_deg','beta_matched','beta_dense_1_12D','I10_over_I0'])
 for qck in cks:
  qi=int(qck.name[3:]);
  if qi>it:break
  _,_,iv,_,_=calc(qck);pk=region[np.argmax(iv[region])];nn=iv/iv[ex] if iv[ex]>1e-25 else np.full_like(iv,np.nan);r=[qi,iv[ex],iv[pk],np.degrees(th[pk]),fit(z,nn)[0],fit(z,nn,dense)[0],np.interp(10,z,nn)];wr.writerow(r);print('H485_DECAY',*r)
(out/'REFERENCE_NOTES.txt').write_text('Sudo et al. 1998 DOI 10.1007/s003480050206 Fig.9: archived manual absolute digitization. Kim et al. 2014 DOI 10.1080/19942060.2014.11015509 Fig.17: archived normalized RNG k-epsilon OpenFOAM digitization. Absolute CFD values omitted unless independently supplied. Published beta=0.21 correlation is for Rc/D=3, not exact Sudo geometry Rc/D=2. Matches use 1,2,5,10D; dense solver fit uses 1–12D at 0.5D. Is is area-average squared transverse velocity / Ub². Q1+BF2 trace on axial interfaces is Q1 because side bubbles vanish. Sudo experimental 100D developed lead-in differs from our 20D computational lead-in. Nondimensional D=Ub=1.\n')
if (run/'physical_history.csv').exists():subprocess.run([sys.executable,str(ROOT/'LIVE_H485.py'),str(run),'--save'],check=True)
print('OUTPUT',out)
