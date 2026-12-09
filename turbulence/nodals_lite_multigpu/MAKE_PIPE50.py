"""Graded, all-tet 50D smooth pipe. First band is explicitly triangulated."""
import argparse,json,pathlib
import numpy as np
from scipy.spatial import Delaunay
from mesh_input import boundary

def moody(Re):
    f=.02
    for _ in range(100): f=1/(-2*np.log10(2.51/(Re*np.sqrt(f))))**2
    return f

def generate(path, Re=1e6, yp=150., nz=64):
    D=1.; U=1.; nu=U*D/Re; L=50*D; R=D/2; f=moody(Re); ut=U*np.sqrt(f/8); y=yp*nu/ut
    ntheta=64; c=np.cos(np.pi/ntheta); h=4*y/c; r1=R-h
    if r1<=0: raise ValueError('target y+ requires excessive first-band width')
    # graded widths grow from the first band into the core; outer 64/64 rings aligned.
    radii=[R,r1,r1-.024,r1-.062,r1-.120,r1-.209,r1-.329,.065]
    counts=[64,64,48,40,32,24,16,8]
    if not np.all(np.diff(radii)<0): raise ValueError('radial grading invalid for these parameters')
    xy=[]
    for j,(r,n) in enumerate(zip(radii,counts)):
        t=2*np.pi*np.arange(n)/n + (np.pi/n if j>=2 and j%2==0 else 0)
        xy.extend(np.c_[r*np.cos(t),r*np.sin(t)])
    xy.append([0.,0.]);xy=np.array(xy);ns=len(xy)
    # Delaunay only inside the first interior ring; enforce two triangles per outer sector.
    tri=list(Delaunay(xy[ntheta:]).simplices+ntheta)
    for j in range(ntheta):
        l=(j+1)%ntheta;tri.extend([(j,l,ntheta+l),(j,ntheta+l,ntheta+j)])
    tri=np.sort(np.array(tri,dtype=np.int32),axis=1)
    q=xy[tri];a=q[:,1]-q[:,0];b=q[:,2]-q[:,0];area=abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2
    z=np.linspace(0,L,nz+1);X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(z,ns)]
    E=[]
    for j in range(nz):
        a,b,c=(tri+j*ns).T; A,B,C=a+ns,b+ns,c+ns
        E.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
    E=np.concatenate(E).astype(np.int32)
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);v=np.linalg.det(J);neg=v<0;E[neg,1:3]=E[neg,1:3][:,::-1];assert np.all(abs(v)>0)
    faces,owner,opp=boundary(E); inlet=(faces<ns).all(1);outlet=(faces>=nz*ns).all(1);wall=((faces%ns)<ntheta).all(1)&~(inlet|outlet)
    assert np.all(wall|inlet|outlet) and wall.sum()==2*ntheta*nz
    wf=faces[wall];we=owner[wall];a,b,c=X[wf].transpose(1,0,2);cr=np.cross(b-a,c-a);normal=cr/np.linalg.norm(cr,axis=1)[:,None];wy=abs(np.einsum('ij,ij->i',normal,X[wf].mean(1)-X[E[we]].mean(1)));assert np.allclose(wy,y,rtol=1e-10,atol=1e-12)
    # Smooth Spalding-law initial profile, clamped to wall-cell sampling distance;
    # this wall-function velocity is not a zero-velocity no-slip trace.
    yd=np.maximum(R-np.linalg.norm(xy,axis=1),y)*ut/nu
    lo=np.zeros(ns);hi=np.full(ns,100.)
    for _ in range(70):
        up=(lo+hi)/2;t=.4*up;sp=up+np.exp(-2.2)*(np.expm1(t)-t-t*t/2-t*t*t/6); lo=np.where(sp<yd,up,lo);hi=np.where(sp>=yd,up,hi)
    iv=ut*(lo+hi)/2;iv*=U*area.sum()/np.sum(area*iv[tri].mean(1))
    vel=np.zeros_like(X);vel[:,2]=np.tile(iv,nz+1);bc=np.zeros_like(X);bc[:ns]=vel[:ns]
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,X=X,E=E,wall_faces=wf,inlet_faces=faces[inlet],outlet_faces=faces[outlet],inlet_velocity=bc,initial_velocity=vel,section_nodes=np.arange(len(X)).reshape(-1,ns),section_tri=tri,section_area=area,section_s=z,axis=np.array([0.,0.,1.]),diameter=D)
    perimeter=2*ntheta*R*np.sin(np.pi/ntheta); dh=4*area.sum()/perimeter
    report=dict(tets=len(E),nodes=len(X),cross_section_triangles=len(tri),axial_intervals=nz,axial_spacing=L/nz,wall_faces=int(wall.sum()),inlet_faces=int(inlet.sum()),outlet_faces=int(outlet.sum()),nominal_D=D,hydraulic_D=dh,L=L,Re=Re,nu=nu,U=U,moody_Darcy=f,reference_dp=f*L/D*U**2/2,reference_utau=ut,centroid_distance_min=float(wy.min()),centroid_distance_max=float(wy.max()),target_yplus=yp,first_radial_band=h,radial_radii=radii,min_volume=float(abs(v).min()/6),max_volume=float(abs(v).max()/6),inlet_min=float(iv.min()),inlet_max=float(iv.max()))
    path.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='meshes/pipe50_re1m_y150.npz');p.add_argument('--nz',type=int,default=64);a=p.parse_args();generate(a.output,nz=a.nz)
