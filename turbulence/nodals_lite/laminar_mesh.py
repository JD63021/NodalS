"""Reflection-symmetric straight pipe mesh; compatible with NodalS-lite NPZ."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay


def generate(path, nr=6, nz=80, diameter=.0889, length_d=50.):
    if nr < 2 or nz < 2 or diameter <= 0 or length_d <= 0:
        raise ValueError('invalid mesh parameters')
    R=diameter/2
    qxy=[[0.,0.]]
    for j in range(1,nr+1):
        theta=np.linspace(0,np.pi/2,2*j+1)
        xy=R*j/nr*np.c_[np.cos(theta),np.sin(theta)]
        xy[0,1]=0.;xy[-1,0]=0.
        qxy.extend(xy)
    qxy=np.array(qxy)
    qt=np.sort(Delaunay(qxy).simplices,axis=1)
    # Reflect the identical quarter triangulation and preserve local vertex ordering
    # during prism subdivision; merging across symmetry planes yields conforming tets.
    xy=[];lookup={};tri=[]
    for sx,sy in ((1,1),(-1,1),(-1,-1),(1,-1)):
        ids=[]
        for v in qxy*[sx,sy]:
            key=tuple(np.round(v/R,13))
            if key not in lookup:lookup[key]=len(xy);xy.append(v)
            ids.append(lookup[key])
        tri.extend(np.array(ids)[qt])
    xy=np.array(xy);tri=np.array(tri,np.int32);ns=len(xy)
    z=np.linspace(0,length_d*diameter,nz+1)
    X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(z,ns)]
    E=[]
    for j in range(nz):
        a,b,c=(tri+j*ns).T;A,B,C=a+ns,b+ns,c+ns
        E.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
    E=np.concatenate(E).astype(np.int32)
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);det=np.linalg.det(J)
    assert np.all(abs(det)>0)
    neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    f=np.sort(E[:,local].reshape(-1,3),axis=1)
    f,counts=np.unique(f,axis=0,return_counts=True)
    assert np.max(counts)==2
    f=f[counts==1]; inlet=np.all(f<ns,axis=1);outlet=np.all(f>=nz*ns,axis=1)
    r=np.linalg.norm(xy,axis=1);w=np.tile(np.isclose(r,R,rtol=1e-10,atol=1e-13),nz+1)
    wall=w[f].all(1)&~(inlet|outlet)
    assert np.all(wall|inlet|outlet)
    # Verify exact discrete reflection of connectivity in both radial directions.
    S={tuple(t) for t in np.sort(E,axis=1)}
    for sx,sy in ((-1,1),(1,-1)):
        perm=np.array([lookup[tuple(np.round(v/R,13))] for v in xy*[sx,sy]])
        p=(np.arange(nz+1)[:,None]*ns+perm).ravel()
        assert all(tuple(t) in S for t in np.sort(p[E],axis=1))
    a=xy[tri];area=abs((a[:,1,0]-a[:,0,0])*(a[:,2,1]-a[:,0,1])-(a[:,1,1]-a[:,0,1])*(a[:,2,0]-a[:,0,0]))/2
    v=2*np.maximum(0,1-(r/R)**2);v[np.isclose(r,R)]=0
    v*=area.sum()/np.sum(area*v[tri].mean(1));U=np.zeros_like(X);U[:,2]=np.tile(v,nz+1)
    bc=np.zeros_like(X);bc[:ns]=U[:ns]
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,X=X,E=E,wall_faces=f[wall],inlet_faces=f[inlet],outlet_faces=f[outlet],inlet_velocity=bc,initial_velocity=U,section_nodes=np.arange(len(X)).reshape(-1,ns),section_tri=tri,section_area=area,section_s=z,axis=np.array([0.,0.,1.]),diameter=diameter)
    print(f'{path}: {len(E)} tetrahedra, {len(X)} nodes; x/y reflection symmetry verified; L/D={length_d:g}')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('output');a.add_argument('--nr',type=int,default=6);a.add_argument('--nz',type=int,default=80);a.add_argument('--diameter',type=float,default=.0889);a.add_argument('--length-d',type=float,default=50.);c=a.parse_args();generate(c.output,c.nr,c.nz,c.diameter,c.length_d)
