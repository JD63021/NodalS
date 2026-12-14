#!/usr/bin/env python3
"""T5 dimensional P1 conduction: conforming material interfaces, volumetric sources."""
import argparse, json, time, itertools, warnings
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve, MatrixRankWarning

P=Path
NQ=np.full((4,4),(5-np.sqrt(5))/20);np.fill_diagonal(NQ,(5+3*np.sqrt(5))/20)
LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])

def orient(X,E):
    E=np.asarray(E,dtype=np.int32).copy()
    d=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1))
    if np.any(abs(d)<1e-30):raise ValueError('degenerate tetrahedron')
    neg=d<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    return E

def slab(c,lev):
    L,W,H=c['dimensions_m']; nx,ny,nz=np.asarray(c['cells'],int)*lev
    if min(L,W,H,nx,ny,nz)<=0:raise ValueError('invalid slab dimensions')
    X=np.stack(np.meshgrid(np.linspace(0,L,nx+1),np.linspace(0,W,ny+1),np.linspace(0,H,nz+1),indexing='ij'),-1).reshape(-1,3)
    ids=np.arange(len(X)).reshape(nx+1,ny+1,nz+1);base=np.array(np.meshgrid(np.arange(nx),np.arange(ny),np.arange(nz),indexing='ij')).reshape(3,-1).T
    parts=[]
    for perm in itertools.permutations(range(3)):
        corners=np.vstack(([0,0,0],np.cumsum(np.eye(3,dtype=int)[list(perm)],axis=0)))
        parts.append(np.stack([ids[tuple((base+a).T)] for a in corners],axis=1))
    E=orient(X,np.concatenate(parts));return X,E,np.zeros(len(E),int)

def cylinder(c,lev):
    R,L=c['radius_m'],c['length_m']; a=c.get('interface_radius_m');nt=int(c['azimuthal_cells'])*lev;nz=int(c['axial_cells'])*lev;nr=int(c['radial_cells_per_region'])*lev
    if min(R,L,nt,nz,nr)<=0 or nt<8 or (a is not None and not 0<a<R):raise ValueError('invalid cylinder geometry')
    radii=np.linspace(0,R,nr+1)[1:] if a is None else np.r_[np.linspace(0,a,nr+1)[1:],np.linspace(a,R,nr+1)[1:]]
    theta=2*np.pi*np.arange(nt)/nt;unit=np.c_[np.cos(theta),np.sin(theta)]
    xy=np.vstack(([[0.,0.]],(radii[:,None,None]*unit[None,:,:]).reshape(-1,2)))
    rings=np.arange(1,len(xy)).reshape(-1,nt);tri=[np.c_[np.zeros(nt,int),rings[0],np.roll(rings[0],-1)]];reg=[np.zeros(nt,int)]
    for j in range(1,len(rings)):
        i,o=rings[j-1],rings[j];ip,op=np.roll(i,-1),np.roll(o,-1)
        tri.extend([np.c_[i,o,op],np.c_[i,op,ip]])
        reg.extend([np.full(nt,int(a is not None and j>=nr))]*2)
    tri=np.sort(np.concatenate(tri),axis=1);reg=np.concatenate(reg);ns=len(xy)
    X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(np.linspace(0,L,nz+1),ns)];parts=[];mat=[]
    for j in range(nz):
        i,b,d=(tri+j*ns).T;I,B,D=i+ns,b+ns,d+ns
        parts.extend([np.c_[i,b,d,D],np.c_[i,b,B,D],np.c_[i,I,B,D]]);mat.extend([reg]*3)
    return X,orient(X,np.concatenate(parts)),np.concatenate(mat)

def assemble_conduction(X,E,region,conductivity,source):
    """Dimensional W/K matrix and W load. Material is cellwise constant."""
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);V=np.linalg.det(J)/6
    if not np.all(V>0):raise ValueError('nonpositive volume')
    g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J))
    k=np.asarray(conductivity,float)[region];q=np.asarray(source,float)[region]
    K=(k*V)[:,None,None]*np.einsum('eia,eja->eij',g,g)
    f=np.broadcast_to((q*V/4)[:,None],(len(E),4)).copy()
    A=coo_matrix((K.ravel(),(np.repeat(E,4,axis=1).ravel(),np.tile(E,(1,4)).ravel())),shape=(len(X),len(X))).tocsr()
    b=np.bincount(E.ravel(),weights=f.ravel(),minlength=len(X));return A,b,K,f,g,V

def topology(E,region):
    F=np.sort(E[:,LOCAL].reshape(-1,3),axis=1);owner=np.repeat(np.arange(len(E)),4);opp=E.ravel()
    order=np.lexsort(F.T[::-1]);F=F[order];owner=owner[order];opp=opp[order]
    starts=np.r_[0,np.flatnonzero(np.any(F[1:]!=F[:-1],axis=1))+1];counts=np.diff(np.r_[starts,len(F)])
    if np.any(counts>2):raise ValueError('nonmanifold face')
    ext=starts[counts==1];pair=starts[counts==2];interface=pair[region[owner[pair]]!=region[owner[pair+1]]]
    return F,owner,opp,ext,interface

def exact(c,X,k,q):
    if c['geometry']=='slab':
        L=c['dimensions_m'][0];x=X[...,0];T0,T1=c['end_temperatures_K'];return T0+(T1-T0)*x/L+q[0]*x*(L-x)/(2*k[0])
    r=np.linalg.norm(X[...,:2],axis=-1);R=c['radius_m'];Tw=c['wall_temperature_K'];a=c.get('interface_radius_m')
    if a is None:return Tw+q[0]*(R*R-r*r)/(4*k[0])
    # Inner and outer regions may both generate heat.
    outer=lambda rr:Tw+q[1]*(R*R-rr*rr)/(4*k[1])+(q[0]-q[1])*a*a/(2*k[1])*np.log(R/rr)
    return np.where(r<=a,outer(a)+q[0]*(a*a-r*r)/(4*k[0]),outer(np.maximum(r,a)))

def write_vtu(path,X,E,T,region,k,q):
    import xml.etree.ElementTree as ET
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian');piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(X)),NumberOfCells=str(len(E)))
    def add(parent,name,a,typ='Float64'):
        a=np.asarray(a);d=ET.SubElement(parent,'DataArray',type=typ,Name=name,NumberOfComponents=str(a.shape[1] if a.ndim==2 else 1),format='ascii');d.text=' '.join(map(str,a.ravel()))
    add(ET.SubElement(piece,'PointData',Scalars='T'),'T',T);cd=ET.SubElement(piece,'CellData');add(cd,'material_id',region,'Int32');add(cd,'conductivity_W_mK',k[region]);add(cd,'heat_source_W_m3',q[region]);add(ET.SubElement(piece,'Points'),'Points',X);cells=ET.SubElement(piece,'Cells');add(cells,'connectivity',E.ravel(),'Int32');add(cells,'offsets',4*np.arange(1,len(E)+1),'Int32');add(cells,'types',np.full(len(E),10),'UInt8');ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

def run_one(c,materials,lev,out,save_fields):
    start=time.perf_counter();X,E,region=(slab if c['geometry']=='slab' else cylinder)(c,lev);n=len(X)
    k=np.array([materials[m]['conductivity_W_mK'] for m in c['materials']],float);q=np.array(c['heat_generation_W_m3'],float)
    if len(q)!=len(k) or len(k)!=int(region.max())+1 or not np.isfinite(k).all() or np.any(k<=0) or not np.isfinite(q).all():raise ValueError('invalid material data')
    ref=c['end_temperatures_K'][0] if c['geometry']=='slab' else c['wall_temperature_K']
    F,owner,opp,ext,inter=topology(E,region);boundary=F[ext];tol=1e-10*max(np.ptp(X,axis=0))
    if c['geometry']=='slab':
        left=np.flatnonzero(abs(X[:,0])<tol);right=np.flatnonzero(abs(X[:,0]-c['dimensions_m'][0])<tol);fixed=np.r_[left,right];bc=np.zeros(n);bc[right]=c['end_temperatures_K'][1]-ref
        groups={'left':ext[np.all(abs(X[boundary,0])<tol,axis=1)],'right':ext[np.all(abs(X[boundary,0]-c['dimensions_m'][0])<tol,axis=1)]}
        nodegroups={'left':left,'right':right}
    else:
        r=np.linalg.norm(X[:,:2],axis=1);fixed=np.flatnonzero(abs(r-c['radius_m'])<tol);bc=np.zeros(n);groups={'outer_wall':ext[np.all(abs(r[boundary]-c['radius_m'])<tol,axis=1)]};nodegroups={'outer_wall':fixed}
    free=np.setdiff1d(np.arange(n),fixed);t=time.perf_counter();A,b,K,f,g,V=assemble_conduction(X,E,region,k,q);assembly=time.perf_counter()-t
    t=time.perf_counter();rhs=b[free]-A[free]@bc
    with warnings.catch_warnings():
        warnings.simplefilter('error',MatrixRankWarning);bc[free]=spsolve(A[free][:,free].tocsc(),rhs)
    solve=time.perf_counter()-t;T=bc+ref;res=A@bc-b
    rel=float(np.linalg.norm(res[free])/max(np.linalg.norm(rhs),1e-30))
    # Direct Fourier flux, outward relative to the given owner cell.
    gradT=np.einsum('ei,eij->ej',bc[E],g)
    def direct(ids):
        x=X[F[ids]];area_vec=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])/2
        sign=np.where(np.einsum('ij,ij->i',area_vec,X[opp[ids]]-x[:,0])>0,-1.,1.);area_vec*=sign[:,None]
        return float(np.sum(-k[region[owner[ids]]]*np.einsum('ij,ij->i',gradT[owner[ids]],area_vec)))
    reactions={name:float(-res[nodes].sum()) for name,nodes in nodegroups.items()};raw={name:direct(ids) for name,ids in groups.items()};raw['all_exterior']=direct(ext)
    heat=float(np.sum(q[region]*V));heat_scale=max(abs(heat),sum(abs(x) for x in reactions.values()),1e-30)
    energy_pct=100*(sum(reactions.values())-heat)/heat_scale;direct_pct=100*(raw['all_exterior']-heat)/heat_scale
    Tex=exact(c,X,k,q);xq=np.einsum('qi,eia->eqa',NQ,X[E]);tq=bc[E]@NQ.T;exq=exact(c,xq,k,q)-ref
    rms=np.sqrt(np.sum(V[:,None]*(tq-exq)**2)/(4*V.sum()));span=max(float(np.ptp(Tex)),1e-30);rms_pct=100*rms/span
    d=dict(test=c['name'],level=lev,nodes=n,tets=len(E),materials=c['materials'],volume_m3=float(V.sum()),material_volume_m3=np.bincount(region,weights=V).tolist(),heat_generated_W=heat,T_min_K=float(T.min()),T_max_K=float(T.max()),T_exact_max_at_nodes_K=float(Tex.max()),max_nodal_error_K=float(np.max(abs(T-Tex))),L2_RMS_K=float(rms),L2_RMS_pct_of_exact_temperature_span=float(rms_pct),linear_residual=rel,reaction_outward_heat_W=reactions,direct_outward_heat_W=raw,reaction_energy_error_pct=float(energy_pct),direct_energy_error_pct=float(direct_pct),dirichlet_error_K=float(np.max(abs(T[fixed]-Tex[fixed]))),matrix_symmetry_relative=float(np.linalg.norm((A-A.T).data)/max(np.linalg.norm(A.data),1e-30)),assembly_s=assembly,solve_s=solve)
    if c['geometry']=='slab':
        L,W,H=c['dimensions_m'];T0,T1=c['end_temperatures_K'];d['analytic_outward_heat_W']={'left':W*H*(k[0]*(T1-T0)/L+q[0]*L/2),'right':W*H*(-k[0]*(T1-T0)/L+q[0]*L/2)}
    else:
        d['analytic_circular_heat_W']=float(np.pi*c['length_m']*(q[0]*c.get('interface_radius_m',c['radius_m'])**2+(q[1]*(c['radius_m']**2-c['interface_radius_m']**2) if len(q)>1 else 0)))
    if len(inter):
        ids=np.unique(F[inter]);local_res=np.einsum('eij,ej->ei',K,bc[E])-f;regional=[];direct_int=[]
        for m in range(len(k)):
            sel=region==m;rr=np.bincount(E[sel].ravel(),weights=local_res[sel].ravel(),minlength=n);regional.append(float(-rr[ids].sum()));sides=np.where(region[owner[inter]]==m,inter,inter+1);direct_int.append(direct(sides))
        coreheat=float(np.sum(q[0]*V[region==0]));scale=max(abs(coreheat),1e-30)
        d.update(interface_faces=len(inter),interface_nodes=len(ids),interface_temperature_mean_K=float(T[ids].mean()),interface_temperature_exact_K=float(exact(c,X[ids],k,q).mean()),interface_reaction_outward_W=regional,interface_direct_outward_W=direct_int,interface_reaction_balance_pct=float(100*sum(regional)/scale),interface_direct_balance_pct=float(100*sum(direct_int)/scale),core_heat_recovery_error_pct=float(100*(regional[0]-coreheat)/scale))
    # Numerical and analytic criteria separated; direct gradient is intentionally diagnostic.
    d['pass']=bool(np.isfinite(T).all() and rel<1e-9 and abs(energy_pct)<1e-7 and d['dirichlet_error_K']<1e-10 and d['matrix_symmetry_relative']<1e-12 and rms_pct<c.get('max_L2_pct',2.) and abs(d.get('interface_reaction_balance_pct',0))<1e-7 and abs(d.get('core_heat_recovery_error_pct',0))<1e-7)
    if save_fields:
        folder=out/(c['name']+'_L'+str(lev));folder.mkdir();np.savez_compressed(folder/'checkpoint.npz',X=X,E=E,material_id=region,T=T,T_exact=Tex,conductivity=k,heat_generation=q);write_vtu(folder/'temperature.vtu',X,E,T,region,k,q)
    d['seconds']=time.perf_counter()-start;return d

def run(cfg):
    prefix=P(cfg['output']);out=prefix.with_name(prefix.name+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000000));out.mkdir(parents=True);(out/'case.json').write_text(json.dumps(cfg,indent=2));print('OUTPUT',out,flush=True)
    rows=[];levels=cfg['levels']
    for c in cfg['benchmarks']:
        previous=None
        for lev in levels:
            d=run_one(c,cfg['materials'],int(lev),out,bool(cfg.get('save_vtu',True) and lev==levels[-1]));
            if previous and previous['L2_RMS_K']>1e-11 and d['L2_RMS_K']>1e-11:d['observed_L2_order']=float(np.log(previous['L2_RMS_K']/d['L2_RMS_K'])/np.log(lev/previous['level']))
            rows.append(d);previous=d;print(json.dumps(d),flush=True);(out/'result.json').write_text(json.dumps({'all_pass':all(x['pass'] for x in rows),'complete':False,'tests':rows},indent=2))
    result={'all_pass':all(x['pass'] for x in rows),'complete':True,'tests':rows};(out/'result.json').write_text(json.dumps(result,indent=2));print('T5', 'PASS' if result['all_pass'] else 'FAIL',flush=True);return 0 if result['all_pass'] else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',nargs='?',default='cases/thermal_T5_solid.case');a=p.parse_args();raise SystemExit(run(json.loads(P(a.case).read_text())))
