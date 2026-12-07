#!/usr/bin/env python3
"""Choi comparison at exact transverse mesh interfaces, not plane-cut estimates."""
from pathlib import Path
import argparse,configparser,csv,sys,subprocess
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('run',nargs='?');p.add_argument('--iteration',type=int);a=p.parse_args()
runs=[Path(a.run).resolve()] if a.run else sorted((root/'results_h447').glob('H491_CHOI180_Y50_TAU_*'),key=lambda r:r.stat().st_mtime,reverse=True)
for run in runs:
 cks=[c for c in (run/'checkpoints').glob('it_*') if c.name[3:].isdigit() and int(c.name[3:])>0 and (c/'solution.txt').is_file() and (c/'FLOW_VERTEX.vtu').is_file() and (a.iteration is None or int(c.name[3:])==a.iteration)]
 if cks: ck=max(cks,key=lambda c:int(c.name[3:]));break
else:raise SystemExit('No completed nonzero H491 checkpoint yet.')
it=int(ck.name[3:]);c=configparser.ConfigParser();c.read(run/'CASE_AT_LAUNCH.case');s=c['pcd'];m=np.load((root/s['mesh']).with_suffix('.npz'));h=m['grid'];q=m['quad'];xy=m['section'];theta=m['theta'];x=m['x'];N=len(xy);ns=len(x);up=int(m['up']);nb=int(m['bend']);D=.0889;Ub=11.92905948
z=np.loadtxt(ck/'solution.txt').ravel();assert len(z)==4*N*ns;v=z[:3*N*ns].reshape(3,ns,N).transpose(1,2,0);pp=z[3*N*ns:].reshape(ns,N)
t=np.c_[np.cos(theta),np.sin(theta),np.zeros(ns)];n=np.c_[-np.sin(theta),np.cos(theta),np.zeros(ns)];us=np.einsum('sni,si->sn',v,t);un=np.einsum('sni,si->sn',v,n);uz=v[:,:,2]
# All BF2 side-wall bubbles vanish on the transverse element interfaces, including corners.
g,w=np.polynomial.legendre.leggauss(3);sg=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]);rules=[]
for i in range(3):
 for j in range(3):
  F=1+sg*[g[i],g[j]];H=F.prod(1)/4;d=np.c_[sg[:,0]*F[:,1],sg[:,1]*F[:,0]]/4;W=np.linalg.det(np.einsum('eid,ia->eda',xy[q],d))*w[i]*w[j];rules.append((H,W))
A=sum(W.sum() for H,W in rules)
def avg(a,square=False):
 return sum(((np.einsum('i,...ei->...e',H,a[...,q])**(2 if square else 1))@W) for H,W in rules)/A
Q=avg(us);I=avg(un,True)+avg(uz,True);P=avg(pp);out=run/'choi_post'/f'it_{it:04d}';out.mkdir(parents=True,exist_ok=True)
ref=np.loadtxt(root/'reference/choi_azore_digitized.csv',delimiter=',',skiprows=1);rows=[];metric=[]
fig,axs=plt.subplots(2,3,figsize=(14,9),sharex=True,sharey=True)
# Use e measured from inner to outer wall, matching old Choi postprocessor.
e=np.linspace(.5,88.4,241);sample=lambda e:np.c_[.5-e/(1000*D),np.zeros_like(e)]
fig2,axs2=plt.subplots(1,5,figsize=(18,4.6),sharex=True,sharey=True)
axis=np.linspace(-.5,.5,101);Y,Z=np.meshgrid(axis,axis,indexing='xy');pts=np.c_[Y.ravel(),Z.ravel()];velocity_range=(min(us.min(),0),max(us.max(),1.))
for k,angle in enumerate([0,45,90,135,180]):
 j=up+round(angle*nb/180);assert abs(theta[j]-np.deg2rad(angle))<1e-12
 def interp(a,pts):return RegularGridInterpolator((h,h),a[j].reshape(len(h),len(h)),bounds_error=True)(pts)
 u=Ub*interp(us,sample(e));ex=ref[ref[:,0]==angle,1:];err=Ub*interp(us,sample(ex[:,0]))-ex[:,1];rmse=np.sqrt(np.mean(err**2));metric.append((angle,len(ex),rmse,100*rmse/Ub,np.mean(err),I[j],Q[j]));rows.extend((angle,ee,uu) for ee,uu in zip(e,u))
 ax=axs.flat[k];ax.plot(e,u,label='NodalS hex k-tau');ax.plot(ex[:,0],ex[:,1],'ko',mfc='none',label='Choi experiment (digitized)');ax.set(title=f'{angle}° | RMSE {100*rmse/Ub:.2f}% Ub',xlabel='e (mm), inner → outer',ylabel='Streamwise velocity (m/s)');ax.grid(alpha=.25)
 # plot e/D increasing inner to outer, so the in-plane velocity is -un.
 U=interp(us,pts).reshape(Y.shape);V=-interp(un,pts).reshape(Y.shape);W=interp(uz,pts).reshape(Y.shape);ax2=axs2[k];cf=ax2.contourf(.5-Y,Z,U,levels=np.linspace(*velocity_range,25),extend='both');stride=8;ax2.quiver((.5-Y)[::stride,::stride],Z[::stride,::stride],V[::stride,::stride],W[::stride,::stride],angles='xy',scale_units='xy',scale=2.5);ax2.set(title=f'{angle}° | Is={I[j]:.4f}',xlabel='e/D',aspect='equal');ax2.set_xlim(0,1)
 np.savez(out/f'SECTION_{angle:03d}.npz',e_over_D=.5-Y,z_over_D=Z,u_over_Ub=U,v_out_over_Ub=V,w_over_Ub=W)
axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center');fig.suptitle('Choi 180° square U-bend | Re 72,600 | graph-digitized experimental points');fig.tight_layout();fig.savefig(out/'CHOI_PROFILES.png',dpi=180);plt.close(fig)
axs2[0].set_ylabel('z/D');fig2.colorbar(cf,ax=axs2.tolist(),label='Streamwise U/Ub',shrink=.75);fig2.suptitle('NodalS secondary vectors and streamwise velocity | common color and arrow scales');fig2.savefig(out/'SECONDARY_SECTIONS.png',dpi=180,bbox_inches='tight');plt.close(fig2)
np.savetxt(out/'profiles.csv',rows,delimiter=',',header='angle_deg,e_mm,u_stream_m_s',comments='');np.savetxt(out/'comparison_metrics.csv',metric,delimiter=',',header='angle_deg,n,RMSE_m_s,RMSE_percent_Ub,bias_m_s,Is,Q_over_target',comments='');np.savetxt(out/'sections.csv',np.c_[x,theta*180/np.pi,P,Q,I],delimiter=',',header='s_over_D,angle_deg,p_over_rho_Ub2,Q_over_target,Is',comments='')
fig,ax=plt.subplots(figsize=(10,5));ax.axvspan(0,3.375*np.pi,alpha=.1,color='gray',label='180° bend');ax.plot(x,I);ax.set(xlabel='Centreline distance from bend entrance / D',ylabel='Secondary intensity Is',title='NodalS secondary-flow generation and decay (no experimental intensity curve supplied)');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'SWIRL_PATH.png',dpi=180);plt.close(fig)
print('RUN',run,'CHECKPOINT',it,'HEXES',len(q)*(ns-1),'AREA/D²',A);print('angle,n,RMSE_m_s,RMSE_percent_Ub,bias_m_s,Is,Q_over_target');print(*[','.join(map(str,r)) for r in metric],sep='\n');print('Flux range',Q.min(),Q.max(),'dP/U_b²',P[0]-P[-1]);print('Kinematic dP m²/s²',(P[0]-P[-1])*Ub**2);print('Reference: Choi experimental markers digitized from Azore figures 4–8; not original numeric database.')
subprocess.run([sys.executable,str(root/'LIVE_H485.py'),str(run),'--save'],check=True);print('OUTPUT',out)
