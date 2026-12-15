"""Geometry-independent strong-no-slip laminar boundary preprocessing."""
import numpy as np
from named_mesh import exterior
from generalized_patches import Ports


def prepare_laminar(cfg,m):
    X=np.ascontiguousarray(m['X'],dtype=np.float64);E=np.ascontiguousarray(m['E'],dtype=np.int32).copy()
    if X.ndim!=2 or X.shape[1]!=3 or not np.isfinite(X).all() or E.ndim!=2 or E.shape[1]!=4 or not len(E) or E.min()<0 or E.max()>=len(X):
        raise ValueError('Invalid tetra mesh')
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);det=np.linalg.det(J)
    if np.any(det==0) or not np.isfinite(det).all():raise ValueError('Degenerate tetrahedron')
    neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    F,owner=exterior(E)
    ix={tuple(f):i for i,f in enumerate(F)};tags=np.full(len(F),-1,dtype=np.int8)
    for tag,name in enumerate(('wall_faces','inlet_faces','outlet_faces')):
        ids=np.array([ix[tuple(sorted(f))] for f in m[name]],dtype=int)
        if not len(ids) or len(np.unique(ids))!=len(ids) or np.any(tags[ids]>=0):raise ValueError('Invalid exterior partition: '+name)
        tags[ids]=tag
    if np.any(tags<0):raise ValueError('Incomplete exterior')
    ports=Ports(cfg,m,X,E,F,owner,tags)
    bc,_,_=ports.inlet_values(np.zeros_like(X),1.,1.)
    wall=np.unique(F[tags==0]);inlet=np.unique(F[tags==1])
    fixed=np.union1d(wall,inlet)
    # Continuous P1 has one value at a shared rim; stationary no-slip takes precedence.
    bc[wall]=0.
    free=np.setdiff1d(np.arange(len(X)),fixed)
    if not len(free):raise ValueError('No free velocity nodes')
    q=ports.diagnostics(bc,np.zeros(len(X)),float(cfg.get('density',1.)))
    if any(q[name]['flow_m3_s']>=0. for name in ports.inlets):raise ValueError('Each inlet must prescribe nonzero net inward velocity after no-slip rim enforcement')
    uf=np.concatenate([free+i*len(X) for i in range(3)])
    wfaces=F[tags==0];wowner=owner[tags==0];cross=np.cross(X[wfaces[:,1]]-X[wfaces[:,0]],X[wfaces[:,2]]-X[wfaces[:,0]]);a=np.linalg.norm(cross,axis=1)/2;n=cross/(2*a[:,None]);n*=np.sign(np.einsum('ij,ij->i',n,X[wfaces].mean(1)-X[E[wowner]].mean(1)))[:,None]
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);inv=np.linalg.inv(J);grad=np.concatenate([-inv.sum(1)[:,None,:],inv],axis=1)
    wall_index={tuple(f):j for j,f in enumerate(wfaces)}
    groups={name:np.array([wall_index[tuple(f)] for f in F[ids]]) for name,ids in ports.walls.items()}
    return dict(X=X,E=E,bc=bc,fixed=fixed,uf=uf,ports=ports,wall=wall,wfaces=wfaces,wowner=wowner,area=a,normal=n,grad=grad,groups=groups)


def laminar_wall_forces(cfg,g,U,P):
    rho=float(cfg.get('density',1.));nu=float(cfg['nu']);e=g['E'][g['wowner']]
    gu=np.einsum('eia,eib->eab',U[e],g['grad'][g['wowner']])
    strain=gu+gu.transpose(0,2,1)-2/3*np.trace(gu,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    n=g['normal'];p=P[g['wfaces']].mean(1);a=g['area']
    traction=p[:,None]*n-nu*np.einsum('eab,eb->ea',strain,n)
    normal=np.einsum('ea,ea->e',traction,n)[:,None]*n
    tang=traction-normal
    result={}
    for name,idx in g['groups'].items():
        if not cfg['boundaries'][name].get('monitor_traction',True):continue
        integ=lambda v:rho*np.sum(a[idx,None]*v[idx],axis=0)
        result[name]=dict(area_m2=float(a[idx].sum()),normal_direct_N=integ(normal).tolist(),direct_shear_N=integ(tang).tolist(),direct_plus_shear_N=integ(traction).tolist(),mean_wall_shear_Pa=float(rho*np.average(np.linalg.norm(tang[idx],axis=1),weights=a[idx])))
    return result
