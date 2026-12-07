#!/usr/bin/env python3
"""Compile the actual solver's C++ host projector and compare with independent SVD."""
import TEST_NODAL_TANGENCY as t
import numpy as np, subprocess, io, tempfile, os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
with tempfile.TemporaryDirectory() as d:
 exe=Path(d)/'native_projector'
 subprocess.run(['c++','-O2','-std=c++17','TEST_NODAL_TANGENCY_HOST.cpp','-o',str(exe)],check=True)
 for name in ['PIPE50_GLOBALSYM_Y150.msh','SUDO90_MIRROR_Y150.msh']:
  x,c,w=t.read(name);n,a=t.geom(x,c,w);ids,avg,P,E,r,ratio=t.projectors(len(x),w,n,a)
  buf=io.StringIO();buf.write(f'{len(x)} {len(w)}\n');np.savetxt(buf,np.c_[w,n,a],fmt=['%d']*3+['%.17g']*4)
  out=subprocess.check_output([str(exe)],input=buf.getvalue(),text=True).splitlines()
  for j,expected in enumerate([P,E]):
   base=j*(len(x)+1);h=out[base].split();J=np.array([list(map(float,line.split())) for line in out[base+1:base+1+len(x)]]).reshape(-1,3,3)
   assert list(map(int,h[1:4]))==np.bincount(r,minlength=4)[1:].tolist();err=np.max(abs(J-expected));assert err<1e-9
   print('NATIVE_HOST_CXX',name,'exact=',j,'ranks=',h[1:4],'max_projector_difference=',f'{err:.3e}','idempotency=',h[4],'PASS')
