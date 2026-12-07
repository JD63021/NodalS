#!/usr/bin/env python3
"""Enayet pressure and profile comparison at the exact 75 degree interface."""
import pathlib as P,sys,subprocess,configparser,json,csv
import numpy as np
from itertools import product
root=P.Path(__file__).resolve().parent
runs=[p for p in (root/'results_h447').glob('H484_ENAYET_*') if (p/'CASE_AT_LAUNCH.case').exists()]
out=P.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else max(runs,key=lambda p:(p/'CASE_AT_LAUNCH.case').stat().st_mtime).resolve()
subprocess.run([sys.executable,str(root/'POST_H479.py'),str(out)],cwd=root,check=True)
c=configparser.ConfigParser();c.read(out/'CASE_AT_LAUNCH.case');s=c['pcd'];mesh=root/s['mesh'];z=np.load(mesh.with_suffix('.npz'));xy=z['section'];quad=z['quad'];cent=z['centers'];theta=z['theta'];m=len(xy);ns=len(cent);npnt=m*ns;it75=int(z['station75']);Ub=float(s.get('inlet_bulk_velocity',1));ref=.198274565
# Exact Q1 trace at station interfaces; BF2 side-face polynomial vanishes on these interfaces.
if not (out/'solution.txt').exists():
 print('No final solution, checkpoint histories only.');sys.exit(0)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
pdir=out/'enayet_post';pdir.mkdir(exist_ok=True)
velcsv=np.loadtxt(out/'velocity.csv',delimiter=',',skiprows=1);normal=np.c_[-np.sin(theta),np.cos(theta),np.zeros(ns)];tangent=np.c_[np.cos(theta),np.sin(theta),np.zeros(ns)];coords=(cent[:,None,:]+xy[None,:,0,None]*normal[:,None,:]+xy[None,:,1,None]*np.array([0,0,1])).reshape(-1,3)
if len(velcsv)!=npnt or np.max(abs(velcsv[:,:3]-coords))>1e-8:raise ValueError('mesh station metadata does not match saved vertex coordinates')
q,w=np.polynomial.legendre.leggauss(3);sg=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]);X=xy[quad];samples=[]
for a,b in product(range(3),repeat=2):
 f=1+sg*np.array([q[a],q[b]]);N=f.prod(axis=1)/4;g=np.c_[sg[:,0]*f[:,1],sg[:,1]*f[:,0]]/4;J=np.einsum('eid,ia->eda',X,g);wt=np.linalg.det(J)*w[a]*w[b];assert np.min(wt)>0;samples.append((N,wt))
A=sum(wt.sum() for N,wt in samples)
def fields(path):
 a=np.loadtxt(path).ravel();assert len(a)==4*npnt;return a[:3*npnt].reshape(3,ns,m).transpose(1,2,0),a[3*npnt:].reshape(ns,m)
def sections(v,p):
 axial=np.einsum('smd,sd->sm',v,tangent);inward=np.einsum('smd,sd->sm',v,normal);vert=v[:,:,2];flux=np.zeros(ns);pressure=np.zeros(ns);intensity=np.zeros(ns)
 for N,wt in samples:
  us=np.einsum('i,sei->se',N,axial[:,quad]);un=np.einsum('i,sei->se',N,inward[:,quad]);uz=np.einsum('i,sei->se',N,vert[:,quad]);pq=np.einsum('i,sei->se',N,p[:,quad]);flux+=us@wt;pressure+=pq@wt;intensity+=(un**2+uz**2)@wt
 return axial,inward,vert,flux,pressure/A,intensity/(A*Ub**2)
v,p=fields(out/'solution.txt');assert np.max(abs(v.reshape(-1,3)-velcsv[:,3:]))<1e-10
ax,inw,vert,flux,ps,I=sections(v,p);dp=float(ps[0]-ps[-1]);metrics=dict(pressure_drop_kinematic=dp,openfoam_boundary_patch_reference_kinematic=ref,deltaP_error_percent=100*(dp/ref-1),inlet_bulk=flux[0]/A,outlet_bulk=flux[-1]/A,prescribed_bulk=Ub,actual_net_flux_relative=(flux[-1]-flux[0])/(A*Ub),outlet_prescribed_flux_relative=flux[-1]/(A*Ub)-1,section75_swirl=float(I[it75]))
exp=np.genfromtxt(root/'reference/enayet/VMFL030_75deg_experimental_digitized.csv',delimiter=',',skip_header=1,usecols=(0,1));flu=np.genfromtxt(root/'reference/enayet/VMFL030_75deg_fluent_digitized.csv',delimiter=',',skip_header=1,usecols=(0,1));ids=np.where(abs(xy[:,1])<1e-10)[0];ids=ids[np.argsort(xy[ids,0])];y=xy[ids,0]+.5;speed=np.linalg.norm(v[it75,ids],axis=1)
np.savetxt(pdir/'PROFILE75.csv',np.c_[y,ax[it75,ids],speed,inw[it75,ids],vert[it75,ids]],delimiter=',',header='outer_to_inner_y_over_D,streamwise_m_s,speed_m_s,inward_m_s,vertical_m_s',comments='')
mask=(exp[:,0]>0)&(exp[:,0]<1)
# Streamwise interpolation is exact along the structured midplane edges; speed magnitude is interpolated from its samples.
for name,values in [('streamwise',ax[it75,ids]),('speed',speed)]:
 diff=np.interp(exp[mask,0],y,values)-exp[mask,1];metrics[name+'_experimental_rmse']=float(np.sqrt(np.mean(diff**2)));metrics[name+'_experimental_rmse_percent_Ub']=100*metrics[name+'_experimental_rmse']/Ub
fig,aa=plt.subplots(figsize=(8,5));aa.plot(y,ax[it75,ids],'-o',ms=3,label='NodalS hex streamwise');aa.plot(y,speed,'--',label='NodalS hex speed');aa.plot(flu[:,0],flu[:,1],label='Fluent digitized');aa.plot(exp[:,0],exp[:,1],'k.',label='Enayet digitized');aa.set(xlabel='y/D (outer to inner)',ylabel='Velocity (m/s)',title='Enayet — 75° cross section');aa.grid(alpha=.3);aa.legend();fig.tight_layout();fig.savefig(pdir/'PROFILE75.png',dpi=200);plt.close(fig)
tri=np.vstack([quad[:,[0,1,2]],quad[:,[0,2,3]]]);fig,aa=plt.subplots(figsize=(7,6));cc=aa.tricontourf(xy[:,0],xy[:,1],tri,ax[it75],levels=20);fig.colorbar(cc,ax=aa,label='Streamwise velocity (m/s)');aa.quiver(xy[:,0],xy[:,1],inw[it75],vert[it75],scale=3);aa.set_aspect('equal');aa.set(xlabel='Inward coordinate (m)',ylabel='z (m)',title='75° secondary flow');fig.tight_layout();fig.savefig(pdir/'SECONDARY75.png',dpi=180);plt.close(fig)
arc=np.r_[cent[:int(z['up'])+1,0],2.8*theta[int(z['up'])+1:int(z['up'])+int(z['bend'])+1],2.8*np.pi/2+cent[int(z['up'])+int(z['bend'])+1:,1]-2.8]
np.savetxt(pdir/'SECTIONS.csv',np.c_[arc,np.rad2deg(theta),flux/A,ps,I],delimiter=',',header='s_over_D_from_bend_entry,angle_deg,bulk_velocity,mean_kinematic_pressure,secondary_intensity',comments='')
fig,aa=plt.subplots();aa.plot(arc,I,'-o',ms=2);aa.axvline(0,c='k',ls=':');aa.axvline(2.8*np.pi/2,c='k',ls=':');aa.set(xlabel='s/D from bend entry',ylabel='Secondary kinetic intensity',title='Enayet — full path');aa.grid(alpha=.3);fig.tight_layout();fig.savefig(pdir/'SWIRL_PATH.png',dpi=180);plt.close(fig)
hist=[]
for ck in sorted((out/'checkpoints').glob('it_*'),key=lambda x:int(x.name.split('_')[-1]) if x.name.split('_')[-1].isdigit() else -1):
 if not (ck/'solution.txt').is_file() or not ck.name.split('_')[-1].isdigit():continue
 vv,pp=fields(ck/'solution.txt');_,_,_,ff,pp,ii=sections(vv,pp);dd=float(pp[0]-pp[-1]);hist.append((int(ck.name.split('_')[-1]),dd,100*(dd/ref-1),ii[it75]))
if hist:np.savetxt(pdir/'PRESSURE_HISTORY.csv',hist,delimiter=',',header='iteration,kinematic_pressure_drop,OF_reference_error_percent,I75',comments='')
# Standard VTK hex vertex representation for ParaView; BF2 interior correction is not represented in this file.
# At exact transverse station faces the BF2 correction vanishes, so the section diagnostics above use the exact trace.
with (pdir/'FLOW_VERTEX.vtu').open('w') as ff:
 def arr(name,data,typ='Float64',nc=1):
  a=np.asarray(data).reshape(-1,nc);ff.write(f'<DataArray type="{typ}" Name="{name}" NumberOfComponents="{nc}" format="ascii">\n');np.savetxt(ff,a,fmt='%d' if typ.startswith(('Int','UInt')) else '%.12e');ff.write('</DataArray>\n')
 cells=np.vstack([np.c_[quad+j*m,quad+(j+1)*m] for j in range(ns-1)])
 ff.write(f'<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n<UnstructuredGrid><Piece NumberOfPoints="{npnt}" NumberOfCells="{len(cells)}">\n<PointData Vectors="velocity_Q1_vertex">\n')
 arr('velocity_Q1_vertex',v.reshape(-1,3),nc=3);arr('kinematic_pressure',p.ravel())
 for fn,name in [('k.txt','k'),('w.txt','tau' if s['model']=='tau' else 'omega'),('nut.txt','nut_projected')]:
  if (out/fn).exists():arr(name,np.loadtxt(out/fn))
 ff.write('</PointData><Points>\n');arr('Points',coords,nc=3);ff.write('</Points><Cells>\n');arr('connectivity',cells.ravel(),'Int64');arr('offsets',8*np.arange(1,len(cells)+1),'Int64');arr('types',np.full(len(cells),12),'UInt8');ff.write('</Cells></Piece></UnstructuredGrid></VTKFile>\n')
(pdir/'metrics.json').write_text(json.dumps(metrics,indent=2));print('H484_ENAYET',json.dumps(metrics,indent=2));print('Comparison plots and CSV:',pdir)
