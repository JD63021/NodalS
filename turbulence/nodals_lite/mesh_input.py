import numpy as np
from pathlib import Path
from run_pipe import mesh
from scipy.spatial.transform import Rotation

def boundary(E):
    local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    keys=np.sort(E[:,local].reshape(-1,3),axis=1)
    order=np.lexsort(keys.T[::-1]); keys=keys[order]
    eq=np.all(keys[1:]==keys[:-1],axis=1)
    if np.any(eq[1:]&eq[:-1]): raise ValueError('nonmanifold face')
    single=~(np.r_[False,eq]|np.r_[eq,False]); owner=order[single]
    return keys[single],owner//4,owner%4

def pipe_case(path,nr=2,nz=10,L=50.,rotated=False):
    X,E,xy,tri,area,z=mesh(nr,nz,L); n=len(X);ns=len(xy)
    rad=np.linalg.norm(xy,axis=1); wall=np.tile(np.isclose(rad,.5),nz+1)
    faces,_,_=boundary(E); inlet=np.all(faces<ns,axis=1); outlet=np.all(faces>=n-ns,axis=1); wf=wall[faces].all(1)&~(inlet|outlet)
    if not np.all(wf|inlet|outlet):raise ValueError('unclassified generated face')
    iv=np.maximum(1-2*rad,.035)**(1/7);iv*=area.sum()/np.sum(area*iv[tri].mean(1))
    U=np.zeros((n,3));U[:,2]=np.tile(iv,nz+1);bc=np.zeros_like(U);bc[:ns]=U[:ns]
    R=Rotation.from_rotvec(np.deg2rad(47)*np.array([1.,2.,3.])/np.sqrt(14)).as_matrix() if rotated else np.eye(3)
    shift=np.array([1.25,-.9,2.1]) if rotated else np.zeros(3)
    X=X@R.T+shift;U=U@R.T;bc=bc@R.T
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,X=X,E=E,wall_faces=faces[wf],inlet_faces=faces[inlet],outlet_faces=faces[outlet],inlet_velocity=bc,initial_velocity=U,section_nodes=np.arange(n).reshape(-1,ns),section_tri=tri,section_area=area,section_s=z,axis=R[:,2],rotation=R,translation=shift,diameter=1.)
    print(f'{path}: cells={len(E)} nodes={n} rotated={rotated}')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--nr',type=int,default=2);p.add_argument('--nz',type=int,default=10);p.add_argument('--L',type=float,default=50);p.add_argument('--rotated',action='store_true');a=p.parse_args();pipe_case(a.output,a.nr,a.nz,a.L,a.rotated)
