"""Reflection-symmetric straight pipe mesh; compatible with NodalS-lite NPZ."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay


def generate(path, nr=4, nz=64, diameter=.0889, length_d=50., re=10000., nu=1.460735e-5):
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
    ub=re*nu/diameter
    U=np.zeros_like(X);U[:,2]=ub
    bc=np.zeros_like(X);bc[:ns]=U[:ns]
    # Four wall bands aligned with the quarter-pressure sampling sections.
    zf=X[f[wall]].mean(axis=1)[:,2]
    q=np.minimum(3,np.floor(4*zf/(length_d*diameter)).astype(int))
    named={'inlet_patch_inlet':f[inlet], 'outlet_patch_outlet':f[outlet]}
    for j in range(4):named[f'patch_wall_{j+1}']=f[wall][q==j]
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,X=X,E=E,wall_faces=f[wall],inlet_faces=f[inlet],outlet_faces=f[outlet],inlet_velocity=bc,initial_velocity=U,section_nodes=np.arange(len(X)).reshape(-1,ns),section_tri=tri,section_area=area,section_s=z,axis=np.array([0.,0.,1.]),diameter=diameter,**named)
    print(f'{path}: {len(E)} tetrahedra, {len(X)} nodes; x/y reflection symmetry verified; L/D={length_d:g}')

    return ub

def main():
    import json
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser()
    p.add_argument('--nr',type=int,default=4);p.add_argument('--nz',type=int,default=64)
    p.add_argument('--re',type=float,default=10000.);p.add_argument('--threads',type=int,default=32)
    p.add_argument('--force',action='store_true');a=p.parse_args()
    if a.nz%4:raise ValueError('nz must be divisible by four for exact 12.5D sections')
    if a.re<=0:raise ValueError('Positive Re required')
    D=.0889;nu=1.460735e-5
    label=f'generalized_cpu_pipe50_re{a.re:g}_nr{a.nr}_nz{a.nz}'
    case=root/'cases'/f'{label}.case';mesh=root/'meshes'/f'{label}.npz'
    if case.exists() and not a.force:
        print('Existing editable case retained:',case);return
    ub=generate(mesh,a.nr,a.nz,D,50.,a.re,nu)
    k=1.5*(.05*ub)**2;omega=k**.5/(.09**.25*.07*D)
    cfg=dict(backend='cpu',turbulence_model='ktau_sst',cpu_threads=a.threads,host_threads=a.threads,wall_threads=a.threads,adaptive_threads=min(a.threads,8),
        mesh=str(mesh),output=str(root/'results'/label),nu=nu,density=1.,inlet_k=k,inlet_tau=1/omega,
        boundaries={'inlet':dict(type='velocity_inlet',velocity=[0,0,ub],k=k,omega=omega),'outlet':dict(type='pressure_outlet',pressure_Pa=0.),**{f'wall_{j+1}':dict(type='wall_function',monitor_traction=True) for j in range(4)}},
        initialization='mesh',bf3=True,bf3_precision='full32',scalar_reconstruction='direct',wall_profile='split',scalar_execution='split',nut_projection='dedicated',
        stabilization_metric='invariant',stabilization_model='bazilevs',wall_quadrature='symmetric_degree6',graddiv=1.,supg=1.,pspg=1.,
        wall_sampling='adaptive',adaptive_spalding_min_yplus=30.,adaptive_spalding_max_yplus=300.,adaptive_tau_yplus=300.,adaptive_geometry_refresh=100,adaptive_ray_max_m=.05,adaptive_centroid_guard=True,adaptive_tau_centroid_guard=True,
        optimized_quadrature=True,fast_interior=2,compact_walls=True,host_parallel=True,host_lean=True,packed_wall_distance=True,momentum_mode='coupled',compact_segregated=False,persistent_flow=False,
        amg_backend='legacy',amg_refresh='cached',amg_rebuild_every=10,amg_smoother='l1jacobi',amg_l1_omega=1.,schur_approximation='block_A',direct_schur=True,nodal_block_backend='native',
        pressure_cache_p1=True,pressure_cache_p2=True,g4b_backend='host',g4c_schur=False,g4c2=False,g4d1=False,
        relaxation=.7,flow_relaxation=.7,momentum_sweeps=10,momentum_damping=.6,pressure_relaxation=.3,pressure_rtol=1e-3,pressure_maxiter=300,
        simple_rtol=.01,simple_maxiter=1,simple_normalization='global',scalar_rtol=.01,scalar_maxiter=150,
        outer_maxiter=1200,outer_rtol=1e-5,global_rtol=.01,fixed_iterations=False,fixed_run_outputs=True,pipe50_diagnostics=True,
        report_every=10,force_every=20,checkpoint_every=100,archive_checkpoints=False,vtu_every=100,live_monitor=True)
    case.parent.mkdir(parents=True,exist_ok=True);case.write_text(json.dumps(cfg,indent=2)+'\n')
    print('Editable case:',case,'Re=',a.re,'Ub=',ub,'k=',k,'omega=',omega)

if __name__=='__main__':main()
