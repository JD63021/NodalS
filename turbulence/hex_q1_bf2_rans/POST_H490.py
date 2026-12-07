#!/usr/bin/env python3
"""Checkpoint-based developed inlet export, 100D friction and profile checks."""
import argparse,configparser,csv,json,sys,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('run',nargs='?');p.add_argument('--iteration',type=int);p.add_argument('--station',type=float,default=90.);a=p.parse_args()
runs=[Path(a.run).resolve()] if a.run else sorted((root/'results_h447').glob('H490_SQUARE100D_Y50_TAU_*'),key=lambda r:r.stat().st_mtime,reverse=True)
choices=[(r,c) for r in runs for c in sorted((r/'checkpoints').glob('it_*'),key=lambda c:int(c.name[3:]) if c.name[3:].isdigit() else -1,reverse=True) if c.name[3:].isdigit() and int(c.name[3:])>0 and all((c/f).is_file() for f in ('solution.txt','k.txt','w.txt','nut.txt','wall_state.txt','FLOW_VERTEX.vtu')) and (a.iteration is None or int(c.name[3:])==a.iteration)]
if not choices:raise SystemExit('No completed nonzero precursor checkpoint found.')
run,ck=choices[0];it=int(ck.name[3:]);c=configparser.ConfigParser();c.read(run/'CASE_AT_LAUNCH.case');s=c['pcd'];assert s['model']=='tau';m=np.load((root/s['mesh']).with_suffix('.npz'));xy=m['section'];q=m['quad'];x=m['x'];N=len(xy);ns=len(x);ub=float(s['inlet_bulk_velocity']);nu=float(s['nu']);Re=ub/nu
# Exact Q1 section integration (side BF2 bubbles vanish on transverse interfaces).
G,W=np.polynomial.legendre.leggauss(3);sg=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]);rules=[]
for i in range(3):
 for j in range(3):
  f=1+sg*[G[i],G[j]];h=f.prod(1)/4;d=np.c_[sg[:,0]*f[:,1],sg[:,1]*f[:,0]]/4;w=np.linalg.det(np.einsum('eid,ia->eda',xy[q],d))*W[i]*W[j];assert min(w)>0;rules.append((h,w))
A=sum(w.sum() for h,w in rules);fM=.02
for j in range(100):fM=(-2*np.log10(2.51/(Re*np.sqrt(fM))))**-2

def read(ck):
 z=np.loadtxt(ck/'solution.txt').ravel();assert z.size==4*ns*N;v=z[:3*ns*N].reshape(3,ns,N).transpose(1,2,0);pp=z[3*ns*N:].reshape(ns,N);k,t,n=[np.loadtxt(ck/f'{f}.txt').reshape(ns,N) for f in ('k','w','nut')];return v,pp,k,t,n

def mean(z):return sum(np.einsum('i,...ei->...e',h,z[...,q])@w for h,w in rules)/A
def l2sq(z):return sum((np.einsum('i,...ei->...e',h,z[...,q])**2)@w for h,w in rules)/A
v,pp,k,t,n=read(ck);u=v[:,:,0];P=mean(pp);Q=mean(u)/ub;I=(l2sq(v[:,:,1])+l2sq(v[:,:,2]))/ub**2
j=int(np.argmin(abs(x-a.station)));assert abs(x[j]-a.station)<1e-8,'Choose a section at multiples of 100/60 D.'
if not 0<j<ns-1:raise SystemExit('Choose an interior extraction station.')
out=run/'precursor_post'/f'it_{it:04d}';out.mkdir(parents=True,exist_ok=True)
print('RUN',run,'CHECKPOINT',it,'Re',Re,'smooth Colebrook f_D',fM,'AREA',A)
print('WHOLE HISTORY: iteration pressure_f error% wall_f error% momentum continuity')
with (run/'physical_history.csv').open() as fh:
 for row in csv.DictReader(fh):
  try:
   ii=int(row['iteration']);fp=2*float(row['delta_p'])/(100*ub**2);fw=4*float(row['cf_area_mean']);mom=float(row['momentum']);cont=float(row['continuity'])
  except (ValueError,KeyError,TypeError):continue
  if ii<=it and (ii%10==0 or ii==it):print(ii, f'{fp:.8g}',f'{100*(fp/fM-1):+.3f}',f'{fw:.8g}',f'{100*(fw/fM-1):+.3f}',f'{mom:.3e}',f'{cont:.3e}')
print('25D quarter pressure and wall friction (section average):')
rim=m['rim'];face_area=np.diff(x)[:,None]*np.linalg.norm(xy[np.roll(rim,-1)]-xy[rim],axis=1)[None,:]
wall=np.loadtxt(ck/'wall_state.txt').reshape(len(x)-1,len(rim),9);wallmag=np.linalg.norm(wall[:,:,6:9],axis=2)
# For the straight swept planar walls, traction3 is the physical face traction. Mesh reader preserves boundary record order.

for a0,b0 in zip([0,25,50,75],[25,50,75,100]):
 fp=2*(np.interp(a0,x,P)-np.interp(b0,x,P))/((b0-a0)*ub**2);sel=(x[:-1]>=a0)&(x[1:]<=b0);fw=8*np.sum(face_area[sel]*wallmag[sel])/(np.sum(face_area[sel])*ub**2);print(a0,b0,'pressure',fp,100*(fp/fM-1),'wall',fw,100*(fw/fM-1))
print('Section flux range / target:',Q.min(),Q.max())
print('Development: station, max U/Ub, flux/target, relative L2 change from extracted station for U,k,tau,nut (%)')
for st in (75,80,85,90,95):
 i=int(np.argmin(abs(x-st)));err=[100*np.sqrt(l2sq(z[i]-z[j])/max(l2sq(z[j]),1e-300)) for z in (u,k,t,n)];print(st,u[i].max()/ub,Q[i],*err)
scale=1/Q[j];uu=u[j]*scale
if not np.all(np.isfinite(uu)) or Q[j]<=0:raise SystemExit('Invalid extracted profile')
np.savez(out/'DEVELOPED_INLET.npz',section=xy,quad=q,u=uu,k=k[j],tau=t[j],nut=n[j],transverse=v[j,:,1:],x_over_D=x[j],scale=scale,iteration=it,source=str(run))
np.savetxt(out/'DEVELOPED_INLET.csv',np.c_[xy,uu,k[j],t[j],n[j],v[j,:,1:]],delimiter=',',header='y_over_D,z_over_D,U_over_Ub,k,tau,nut,v,w',comments='')
np.savetxt(out/'sections.csv',np.c_[x,P,Q,I,u.max(1)],delimiter=',',header='x_over_D,p,flux_over_target,transverse_intensity,Umax',comments='')
fig,axs=plt.subplots(2,2,figsize=(10,8));mask=abs(xy[:,1])<1e-12;order=np.argsort(xy[mask,0]);xx=xy[mask,0][order]
for ax,z,name in zip(axs.flat,(u,k,t,n),('U / Ub','k','tau','nut')):
 for st in (75,80,85,90,95):
  i=int(np.argmin(abs(x-st)));ax.plot(xx,z[i,mask][order]/(ub if name=='U / Ub' else 1),label=f'{st}D')
 ax.set(xlabel='y/D',ylabel=name);ax.grid();ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(out/'DEVELOPMENT.png',dpi=180);plt.close(fig)
subprocess.run([sys.executable,str(root/'LIVE_H485.py'),str(run),'--save'],check=True)
print('Export station',x[j],'D; velocity flux scale',scale,'Umax/Ub',uu.max()/ub);print('OUTPUT',out)
