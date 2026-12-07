#!/usr/bin/env python3
"""Straight extruded pipe: physical flux, hydraulic D, wall drag and pressure slope."""
import pathlib,sys,json,configparser
import numpy as np
root=pathlib.Path(__file__).resolve().parent
if len(sys.argv)==3: mesh,out=map(pathlib.Path,sys.argv[1:]);
else:
 if len(sys.argv)==2: case=pathlib.Path(sys.argv[1])
 else:
  candidates=list((root/'results_h4').glob('*/case.ini'))
  if not candidates: raise SystemExit('No completed run; specify case or mesh and result directory')
  case=max(candidates,key=lambda p:p.stat().st_mtime)
 c=configparser.ConfigParser();c.read(case);s=c['h4'];mesh=root/s['mesh'];out=root/s['output']
lines=mesh.read_text().splitlines();i=lines.index('$Nodes');n=int(lines[i+1]);v=np.array([[float(t) for t in l.split()] for l in lines[i+2:i+2+n]]);ids={int(row[0]):j for j,row in enumerate(v)};x=v[:,1:];i=lines.index('$Elements');m=int(lines[i+1]);faces={1:[],2:[],3:[]}
for line in lines[i+2:i+2+m]:
 a=list(map(int,line.split()));
 if a[1]==3:faces[a[3]].append([ids[t] for t in a[3+a[2]:]])
vel=np.loadtxt(out/'velocity.csv',delimiter=',',skiprows=1)[:,3:];p=np.loadtxt(out/'solution.txt')[-n:];w=np.loadtxt(out/'wall.csv',delimiter=',',skiprows=1,ndmin=2);assert len(w)==len(faces[3]);assert len(vel)==n
# Gauss face integration of Q1 physical traces. Face corner order may be reversed.
sig=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]);a=1/np.sqrt(3);q=np.array([[-a,-a],[a,-a],[a,a],[-a,a]]);N=np.prod(1+q[:,None,:]*sig[None,:,:],axis=2)/4;grad=np.empty((4,4,2));grad[:,:,0]=sig[None,:,0]*(1+q[:,None,1]*sig[None,:,1])/4;grad[:,:,1]=sig[None,:,1]*(1+q[:,None,0]*sig[None,:,0])/4
xy=x[np.array(faces[1])];J=np.einsum('eid,qia->eqda',xy,grad);weight=np.linalg.norm(np.cross(J[:,:,:,0],J[:,:,:,1]),axis=2);area=weight.sum();z=np.unique(x[:,2]);L=z[-1]-z[0];perimeter=w[:,0].sum()/L;D=4*area/perimeter;Ub=1.;
# mesh generator repeats identical xy nodes in each z layer; use coordinate lookup for general ordering.
lookup={(round(a,13),round(b,13),round(c,13)):i for i,(a,b,c) in enumerate(x)};q0=np.array(faces[1]);flux=[];pres=[]
for zz in z:
 ind=np.array([[lookup[(round(x[j,0],13),round(x[j,1],13),round(zz,13))] for j in row] for row in q0]);flux.append(float(np.sum(weight*np.einsum('qi,ei->eq',N,vel[ind,2]))));pres.append(float(np.sum(weight*np.einsum('qi,ei->eq',N,p[ind]))/area))
flux=np.array(flux);pres=np.array(pres);wz=x[np.array(faces[3]),2];wlo=wz.min(axis=1);whi=wz.max(axis=1);drag=-w[:,0]*w[:,7];
# Normal from actual wall polygons, not the radial direction to the ideal circle.
fv=x[np.array(faces[3])];normals=np.cross(fv[:,1]-fv[:,0],fv[:,3]-fv[:,0]);normals/=np.linalg.norm(normals,axis=1)[:,None];normal_max=float(np.max(np.abs(np.einsum('ei,eki->ek',normals,vel[np.array(faces[3])]))))
nu=None
if (out/'case.ini').exists():
 c=configparser.ConfigParser();c.read(out/'case.ini');nu=float(c['h4']['nu'])
if nu is None: nu=1/60000
Re=Ub*D/nu;f=.02
for _ in range(40):f=1/(2*np.log10(Re*np.sqrt(f))-.8)**2
print(f'H4_POST hex_pipe D_h={D:.8g} Re_h={Re:.8g} Q_in_prescribed={area:.8g} Q_out={flux[-1]:.8g} global_flux_error={(flux[-1]/area-1)*100:.4f}% normal_vertex_max={normal_max:.3e}')
print(f'whole: wall_f={2*drag.sum()/(perimeter*L*Ub**2)*4:.8g} pressure_drop_f={2*D*(pres[0]-pres[-1])/(L*Ub**2):.8g} Moody_smooth={f:.8g}')
rows=[]
for j in range(4):
 lo=z[0]+j*L/4;hi=lo+L/4;fraction=np.maximum(0,np.minimum(whi,hi)-np.maximum(wlo,lo))/(whi-wlo);sel=(z>=lo-1e-12)&(z<=hi+1e-12);fw=8*np.dot(drag,fraction)/np.dot(w[:,0],fraction)/Ub**2;fp=2*D*(np.interp(lo,z,pres)-np.interp(hi,z,pres))/(hi-lo)/Ub**2;fs=-2*D*np.polyfit(z[sel],pres[sel],1)[0]/Ub**2 if sel.sum()>1 else float('nan');yp=np.average(w[:,4],weights=w[:,0]*fraction);row=dict(segment=j+1,z0=lo,z1=hi,wall_f=fw,pressure_drop_f=fp,pressure_slope_f=fs,wall_error_pct=100*(fw/f-1),slope_error_pct=100*(fs/f-1),mean_yplus=yp);rows.append(row);print(f'quarter {j+1}: wall={fw:.6g} ({row["wall_error_pct"]:+.2f}%) pressure_slope={fs:.6g} ({row["slope_error_pct"]:+.2f}%) y+={yp:.2f}')
result=dict(Dh=D,Re_h=Re,area=area,Moody_smooth=f,wall_f=8*drag.sum()/w[:,0].sum(),pressure_drop_f=2*D*(pres[0]-pres[-1])/L,global_flux_error=flux[-1]/area-1,physical_flux_deficit_at_90pct=1-np.interp(z[0]+.9*L,z,flux)/area,wall_normal_vertex_max=normal_max,wall_normal_max=normal_max,quarters=rows)
(out/'physical_metrics.json').write_text(json.dumps(result,indent=2)+'\n');print('physical flux only; no PSPG stabilization flux audit; pressure is modeled kinematic pressure')
