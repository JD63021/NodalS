#!/usr/bin/env python3
"""Regression only: map rotated straight-pipe fields into original test frame."""
import pathlib as P, numpy as np, shutil, subprocess, sys, json
root=P.Path(__file__).resolve().parent
out=P.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else max((root/'results_h447').glob('H453_rotated_frame_*'),key=lambda p:p.stat().st_mtime)
if not (out/'solution.txt').exists():raise SystemExit('No completed rotated field')
R=np.loadtxt(root/'meshes/H453_rotation.txt');dst=out/'straight_frame_post';dst.mkdir(exist_ok=True)
v=np.loadtxt(out/'velocity.csv',delimiter=',',skiprows=1);v[:,:3]=(v[:,:3]-[2,-3,4])@R;v[:,3:]=v[:,3:]@R
# POST_H4 uses exact mesh coordinates rather than floating-point grouping of transformed coordinates.
l=(root/'meshes/h447_50D_RE1M_Y150.msh').read_text().splitlines();i=l.index('$Nodes');n=int(l[i+1]);v[:,:3]=np.array([list(map(float,a.split()[1:])) for a in l[i+2:i+2+n]])
np.savetxt(dst/'velocity.csv',v,delimiter=',',header='x,y,z,u,v,w',comments='');w=np.loadtxt(out/'wall.csv',delimiter=',',skiprows=1);w[:,[8,9,7]]=w[:,[8,9,7]]@R;np.savetxt(dst/'wall.csv',w,delimiter=',',header='area,y,speed,utau,yplus,beta,omega,traction_z,traction_x,traction_y',comments='');
for name in ['solution.txt','case.ini']:shutil.copy2(out/name,dst/name)
subprocess.run([sys.executable,str(root/'POST_H4.py'),str(root/'meshes/h447_50D_RE1M_Y150.msh'),str(dst)],check=True)
