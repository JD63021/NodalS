"""Build single-region NodalS NPZ from a tagged linear tetrahedral mesh."""
import argparse
import json
from pathlib import Path
import numpy as np
from generalized_patches import Ports

LOCAL = np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])


def exterior(E):
    keys = np.sort(E[:,LOCAL].reshape(-1,3),axis=1)
    order = np.lexsort(keys.T[::-1]); keys = keys[order]
    eq = np.all(keys[1:]==keys[:-1],axis=1)
    if np.any(eq[1:] & eq[:-1]):
        raise ValueError('Nonmanifold tet faces')
    single = ~(np.r_[False,eq] | np.r_[eq,False])
    return keys[single], order[single]//4


def build_mesh(X, E, patches, cfg, scale=1.):
    X = np.asarray(X,dtype=float)*float(scale)
    E = np.asarray(E)
    if X.ndim!=2 or X.shape[1]!=3 or not np.isfinite(X).all() or not np.isfinite(scale) or scale<=0:
        raise ValueError('Invalid coordinates or scale')
    if E.ndim!=2 or E.shape[1]!=4 or E.dtype.kind not in 'iu' or not len(E) or E.min()<0 or E.max()>=len(X):
        raise ValueError('Expected valid linear tetrahedra')
    ids, inv = np.unique(E,return_inverse=True)
    remap = np.full(len(X),-1,dtype=np.int64); remap[ids]=np.arange(len(ids))
    E=inv.reshape(-1,4).astype(np.int32);X=X[ids]
    det=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1))
    if np.any(det==0) or not np.isfinite(det).all(): raise ValueError('Degenerate tetrahedra')
    neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    if len(np.unique(np.sort(E,axis=1),axis=0))!=len(E): raise ValueError('Duplicate tetrahedra')
    F,owner=exterior(E);tags=np.full(len(F),-1,dtype=np.int8)
    index={tuple(f):i for i,f in enumerate(F)}
    mapping=cfg['boundaries']
    if set(patches)!=set(mapping): raise ValueError('Physical surface names must match boundaries exactly')
    groups={0:[],1:[],2:[]};physical=[];d=dict(X=X,E=E)
    for name,bc in mapping.items():
        typ=bc['type'];tag={'wall_function':0,'slip':0,'no_slip':0,'velocity_inlet':1,'pressure_outlet':2}[typ]
        f=np.asarray(patches[name])
        if f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not len(f) or f.min()<0 or f.max()>=len(remap): raise ValueError('Invalid triangle patch '+name)
        f=remap[f]
        if np.any(f<0): raise ValueError('Patch contains unused node '+name)
        try: ix=np.array([index[tuple(v)] for v in np.sort(f,axis=1)])
        except KeyError as e: raise ValueError('Non-exterior patch '+name) from e
        if len(np.unique(ix))!=len(ix) or np.any(tags[ix]>=0): raise ValueError('Overlapping patch '+name)
        tags[ix]=tag;f=F[ix].astype(np.int32);groups[tag].append(f)
        d[('patch_' if tag==0 else 'inlet_patch_' if tag==1 else 'outlet_patch_')+name]=f
        if typ in ('wall_function','no_slip'): physical.append(f)
    if np.any(tags<0) or not all(groups.values()) or not physical: raise ValueError('Need complete exterior, inlet, outlet, and physical wall')
    for i,key in enumerate(('wall_faces','inlet_faces','outlet_faces')):d[key]=np.concatenate(groups[i])
    d['traction_faces']=np.concatenate(physical);d['turbulence_wall_faces']=d['traction_faces'].copy()
    p=Ports(cfg,d,X,E,F,owner,tags)
    u,_,_=p.inlet_values(np.zeros_like(X),1.,1.)
    d['inlet_velocity']=u;d['initial_velocity']=u.copy()
    return d


def read_gmsh(path):
    try: import meshio
    except ImportError as e: raise RuntimeError('Install meshio to import a tagged Gmsh file') from e
    m=meshio.read(path)
    E=m.get_cells_type('tetra');tri=m.get_cells_type('triangle')
    tags=m.get_cell_data('gmsh:physical','triangle')
    names={int(v[0]):name for name,v in m.field_data.items() if int(v[1])==2}
    if set(np.unique(tags))-set(names): raise ValueError('Every exterior triangle needs a named physical surface')
    patches={names[int(tag)]:tri[tags==tag] for tag in np.unique(tags)}
    return m.points,E,patches


def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('case');p.add_argument('output');p.add_argument('--scale',type=float,default=1.);a=p.parse_args()
    cfg=json.loads(Path(a.case).read_text());X,E,patches=read_gmsh(a.source)
    d=build_mesh(X,E,patches,cfg,a.scale);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);np.savez(out,**d)
    print('NAMED_MESH',out,'nodes',len(d['X']),'tets',len(d['E']))

if __name__=='__main__':main()
