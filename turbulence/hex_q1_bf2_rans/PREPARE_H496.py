#!/usr/bin/env python3
"""Build a fine, nested Q1 representation of H495's analytical full-radius inlet."""
from pathlib import Path
import numpy as np
import argparse, hashlib, json, configparser
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mesh',default='meshes/H485_SUDO90_Y50.msh',choices=['meshes/H485_SUDO90_Y50.msh','meshes/H489_SUDO90_Y50_104K.msh']);p.add_argument('--subdivisions',type=int,default=16);p.add_argument('--baseline',type=Path);p.add_argument('--tau-scale',type=float);a=p.parse_args()
mesh=R/a.mesh;m=np.load(mesh.with_suffix('.npz'));xy=m['section'];q=m['quad'];X=xy[q];n=a.subdivisions
if n<8 or n>32: p.error('use 8–32 reference subdivisions per parent quad')
alpha=.137
sg=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
def shape(r):return (1+np.asarray(r)[...,None,:]*sg).prod(-1)/4
raw=lambda x: np.maximum(0.,1.-2*np.linalg.norm(x,axis=-1))**alpha
rr=np.linspace(-1,1,n+1);grid=np.array([(r,s) for r in rr for s in rr]);U=raw(np.einsum('ki,eid->ekd',shape(grid),X)).reshape(len(q),n+1,n+1)
g,w=np.polynomial.legendre.leggauss(3);r=np.array([(x,y) for x in g for y in g]);W=np.outer(w,w).ravel();ff=1+r[:,None,:]*sg;H=shape(r);der=np.stack((sg[:,0]*ff[:,:,1],sg[:,1]*ff[:,:,0]),axis=2)/4;wt=np.linalg.det(np.einsum('eid,qia->eqda',X,der))*W
assert (wt>0).all();pts=np.einsum('qi,eid->eqd',H,X);v=raw(pts);A=wt.sum();exact_scale=A/(wt*v).sum();v*=exact_scale
t=(r+1)/2*n;ij=np.minimum(t.astype(int),n-1);a0=t-ij;vv=np.zeros_like(v)
for sx,sy in ((0,0),(1,0),(1,1),(0,1)):
 vv+=U[:,ij[:,0]+sx,ij[:,1]+sy]*(a0[:,0] if sx else 1-a0[:,0])*(a0[:,1] if sy else 1-a0[:,1])
scale=A/(wt*vv).sum();vv*=scale
coarse=raw(xy)[q]@H.T;coarse*=A/(wt*coarse).sum()
meta=dict(profile='Zagarola-Smits-inspired full-radius power law, fine nested mapped Q1',exponent=alpha,mesh=a.mesh,mesh_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(),section_sha256=hashlib.sha256(mesh.with_suffix('.npz').read_bytes()).hexdigest(),parent_quads=len(q),reference_subdivisions=n,reference_quads=len(q)*n*n,gauss_points=9*len(q),area=float(A),target_flux=float(A),mapped_flux=float((wt*vv).sum()),scale=float(scale),analytical_scale_same_mesh=float(exact_scale),weighted_RMS_over_Ub=float(np.sqrt((wt*(vv-v)**2).sum()/A)),max_error_over_Ub=float(np.max(abs(vv-v))),coarse_nodal_weighted_RMS_over_Ub=float(np.sqrt((wt*(coarse-v)**2).sum()/A)),mapped_min=float(vv.min()),mapped_max=float(vv.max()),centerline=float(scale),analytic_max=float(v.max()),kinetic_mapped=float((wt*vv**3).sum()/A/2),kinetic_analytic=float((wt*v**3).sum()/A/2))
# Store parent bounding boxes, bilinear vertices, and a regularly spaced Q1 subgrid in reference coordinates.
rows=np.c_[X.min(1),X.max(1),X.reshape(len(q),8),U.reshape(len(q),-1)]
values=',\n'.join(','.join(format(float(v),'.17g') for v in row) for row in rows)
header='''#pragma once
// H496: frozen raw power-law values on nested Q1 subgrid. Shared evaluator used by host and CUDA.
static const double h496_host[]={@VALUES@};
#ifdef __CUDACC__
static __device__ const double h496_device[]={@VALUES@};
#endif
HX_HD static inline double h484_mapped_value(double y,double z){
#ifdef __CUDA_ARCH__
 const double *d=h496_device;
#else
 const double *d=h496_host;
#endif
 constexpr int N=@N@, stride=12+(N+1)*(N+1);
 for(int e=0;e<@E@;e++){
  const double *a=d+stride*e;
  if(y<a[0]-1e-10||z<a[1]-1e-10||y>a[2]+1e-10||z>a[3]+1e-10)continue;
  const double *b=a+4;double r=0,s=0;
  for(int it=0;it<20;it++){
   double Y=0,Z=0,Yr=0,Ys=0,Zr=0,Zs=0;
   for(int j=0;j<4;j++){double R=(j==0||j==3)?-1.:1.,S=j<2?-1.:1.;double h=.25*(1+R*r)*(1+S*s),hr=.25*R*(1+S*s),hs=.25*S*(1+R*r);Y+=h*b[2*j];Z+=h*b[2*j+1];Yr+=hr*b[2*j];Ys+=hs*b[2*j];Zr+=hr*b[2*j+1];Zs+=hs*b[2*j+1];}
   double dy=Y-y,dz=Z-z,det=Yr*Zs-Ys*Zr;if(fabs(det)<1e-20)break;
   if(fabs(dy)+fabs(dz)<1e-13){if(fabs(r)<=1.+1e-8&&fabs(s)<=1.+1e-8){double x=fmin((double)N,fmax(0.,(r+1)*N*.5)),v=fmin((double)N,fmax(0.,(s+1)*N*.5));int i=(int)x,j=(int)v;if(i==N)i--;if(j==N)j--;double t=x-i,u=v-j;const double *f=a+12+i*(N+1)+j;return (1-t)*(1-u)*f[0]+t*(1-u)*f[N+1]+t*u*f[N+2]+(1-t)*u*f[1];}break;}
   r-=(Zs*dy-Ys*dz)/det;s-=(-Zr*dy+Yr*dz)/det;
  }
 }
 return NAN;
}
'''.replace('@VALUES@',values).replace('@N@',str(n)).replace('@E@',str(len(q)))
(R/'source').mkdir(exist_ok=True);hp=R/'source/h496_zs_q1.hpp';hp.write_text(header);meta['header_sha256']=hashlib.sha256(hp.read_bytes()).hexdigest();(R/'source/h496_inlet.json').write_text(json.dumps(meta,indent=2)+'\n')
np.savetxt(R/'source/h496_inlet_gauss.csv',np.c_[pts.reshape(-1,2),wt.ravel(),v.ravel(),vv.ravel(),coarse.ravel()],delimiter=',',header='y,z,weight,analytic_normalized,mapped_normalized,coarse_nodal_normalized',comments='')
# Preserve actual earlier Sudo developed settings where available, without touching old cases.
base=a.baseline or R/'results_h447/H485_SUDO90_Y50_TAU_DEVELOPED_20261206_174516_240981/CASE_AT_LAUNCH.case'
if base.is_dir():base=base/'CASE_AT_LAUNCH.case'
if not base.is_file():base=R/'cases/H485_SUDO90_Y50_TAU.case'
c=configparser.ConfigParser();c.read(base);s=c['pcd'];s.update(mesh=a.mesh,output='results_h447/H496_SUDO90_Y50_TAU_ZS_Q1',model='tau',inlet_profile='mapped_q1',inlet_bulk_velocity='1.0',inlet_radius='.5',bend_radius='2.0',enayet_tangent_initialization='true',restart_from='',max_outer='100',outer_rtol='1e-3',force_outer_iterations='false',checkpoint_interval='10',live_gui='true',skip_legacy_schur='true')
if a.tau_scale is not None:s['tau_scale']=str(a.tau_scale)
elif base.name!='CASE_AT_LAUNCH.case':s['tau_scale']='1.0'
with (R/'cases/H496_SUDO90_Y50_TAU_ZS_Q1.case').open('w') as f:c.write(f)
print('BASE CASE',base,'SUPG',s['tau_scale'],'PSPG',s['pspg_tau_scale']);print(json.dumps(meta,indent=2))
