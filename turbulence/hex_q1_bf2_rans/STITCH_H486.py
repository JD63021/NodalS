#!/usr/bin/env python3
"""Freeze a developed Q1 section into a host/CUDA inlet evaluator, preserving bilinear basis."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('profile',nargs='?');a=p.parse_args()
if a.profile:src=Path(a.profile).resolve()
else:
 candidates=list((root/'results_h447').glob('H486_PIPE100D_Y50_TAU_*/precursor_post/it_*/DEVELOPED_INLET.npz'))
 if not candidates:raise SystemExit('First run POST_H486.py on a completed precursor checkpoint.')
 src=max(candidates,key=lambda p:p.stat().st_mtime)
z=np.load(src);m=np.load(root/'meshes/H485_SUDO90_Y50.npz');xy=z['section'];q=z['quad'];u=z['u'];assert np.array_equal(xy,m['section']) and np.array_equal(q,m['quad']),'Inlet section must match H485 exactly';assert np.isfinite(u).all() and len(u)==len(xy)
# 4x(y,z,U) plus bounding box. Each candidate evaluated with inverse bilinear mapping.
X=xy[q];rows=np.c_[X.min(1),X.max(1),np.concatenate([X,u[q][...,None]],axis=2).reshape(len(q),12)]
vals=',\n'.join(','.join(format(float(v),'.17g') for v in row) for row in rows)
header='''#pragma once
// H486 frozen exact Q1 developed velocity; generated from precursor checkpoint.
static const double h486_host[] = {\n@VALS@\n};
#ifdef __CUDACC__
static __device__ const double h486_device[] = {\n@VALS@\n};
#endif
HX_HD static inline double h484_mapped_value(double y,double z){
#ifdef __CUDA_ARCH__
 const double *d=h486_device;
#else
 const double *d=h486_host;
#endif
 for(int e=0;e<@N@;e++){
  const double *a=d+16*e;
  if(y<a[0]-1e-10||z<a[1]-1e-10||y>a[2]+1e-10||z>a[3]+1e-10)continue;
  const double *b=a+4;double r=0,s=0;
  for(int it=0;it<15;it++){
   double Y=0,Z=0,Yr=0,Ys=0,Zr=0,Zs=0;
   for(int j=0;j<4;j++){double R=(j==0||j==3)?-1.:1.,S=j<2?-1.:1.;double h=.25*(1+R*r)*(1+S*s),hr=.25*R*(1+S*s),hs=.25*S*(1+R*r);Y+=h*b[3*j];Z+=h*b[3*j+1];Yr+=hr*b[3*j];Ys+=hs*b[3*j];Zr+=hr*b[3*j+1];Zs+=hs*b[3*j+1];}
   double dy=Y-y,dz=Z-z,det=Yr*Zs-Ys*Zr;if(fabs(det)<1e-20)break;
   if(fabs(dy)+fabs(dz)<1e-12){if(fabs(r)<=1.+1e-8&&fabs(s)<=1.+1e-8){double U=0;for(int j=0;j<4;j++){double R=(j==0||j==3)?-1.:1.,S=j<2?-1.:1.;U+=.25*(1+R*r)*(1+S*s)*b[3*j+2];}return U;}break;}
   r-=(Zs*dy-Ys*dz)/det;s-=(-Zr*dy+Yr*dz)/det;
  }
 }
 return NAN;
}
'''.replace('@VALS@',vals).replace('@N@',str(len(q)))
(root/'source/h486_developed.hpp').write_text(header)
meta=dict(profile=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),station=float(z['x_over_D']),iteration=int(z['iteration']),nodes=len(xy),quads=len(q),Umax=float(u.max()),centerline=float(u[np.argmin(np.linalg.norm(xy,axis=1))]))
(root/'source/h486_developed.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2));print('Generated source/h486_developed.hpp; compile BUILD_H486_STITCH.sh cuda before using developed inlet.')
