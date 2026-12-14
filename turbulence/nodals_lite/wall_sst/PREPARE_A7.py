#!/usr/bin/env python3
"""Half-domain CAD surface -> three explicit prism-split tet layers -> constrained Delaunay core -> exact reflection."""
import argparse,json,subprocess,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from a7_half_surface import half_surface,L,W,H,G,XMIN,XMAX,YMAX,ZMAX
LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])

def boundary(E):
    k=np.sort(E[:,LOCAL].reshape(-1,3),axis=1);order=np.lexsort(k.T[::-1]);s=k[order];eq=np.all(s[1:]==s[:-1],axis=1)
    assert not np.any(eq[1:]&eq[:-1]),'Non-manifold tetrahedron face'
    single=~(np.r_[False,eq]|np.r_[eq,False]);return s[single],order[single]//4,order[single]%4

def key(F):
    s=np.sort(np.asarray(F),axis=1);return s[np.lexsort(s.T[::-1])]

def edges(F):
    e=np.sort(np.asarray(F)[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);u,c=np.unique(e,axis=0,return_counts=True);assert c.max()<=2;return u[c==1]

def loops(E):
    adj=defaultdict(list)
    for a,b in E:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
    assert all(len(v)==2 for v in adj.values()),'Open/non-manifold planar patch loop'
    out=[];left=set(adj)
    while left:
        a=min(left);p=-1;b=a;seq=[]
        while True:
            seq.append(b);left.remove(b);n=next(t for t in adj[b] if t!=p);p,b=b,n
            if b==a:break
        out.append(np.asarray(seq,dtype=np.int32))
    return out

def det(X,E):return np.einsum('ij,ij->i',X[E[:,1]]-X[E[:,0]],np.cross(X[E[:,2]]-X[E[:,0]],X[E[:,3]]-X[E[:,0]]))

def orient(X,E):
    d=det(X,E);assert np.min(abs(d))>1e-20,'Degenerate tet';E=E.copy();i=d<0;E[i,1:3]=E[i,1:3][:,::-1];return E

def inflate(X,faces,h,growth):
    layernames=[k for k in faces if k.startswith('body_') or k.startswith('ground')]
    n=len(X);D=np.zeros_like(X);groups=defaultdict(list);center=np.array([-L/2,0,G+H/2])
    for name in layernames:
        F=faces[name];P=X[F];N=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);
        if name.startswith('body_'):
            N[np.einsum('ij,ij->i',N,P.mean(1)-center)<0]*=-1
        else:N[np.einsum('ij,j->i',N,[0,0,1])<0]*=-1
        sums=np.zeros_like(X)
        for j in range(3):np.add.at(sums,F[:,j],N)
        for i in np.unique(F):
            v=sums[i];assert np.linalg.norm(v)>0;groups[int(i)].append(v/np.linalg.norm(v))
    ids=np.array(sorted(groups),dtype=np.int32)
    for i in ids:
        A=np.array(groups[int(i)]);axes=[0,2] if X[i,1]==0 else [0,1,2]
        d=np.linalg.lstsq(A[:,axes],np.ones(len(A)),rcond=.12)[0];D[i,axes]=d
        assert np.linalg.norm(d)<=2.5 and np.min(A@D[i])>.45,('Invalid normal offset',i,A,D[i])
    # Ground split patch nodes share a single extrusion. Mirror-plane nodes remain on that plane.
    heights=np.cumsum(h*growth**np.arange(3));assert 2*heights[-1]<G, 'Inflation layers close the clearance'
    maps=[np.arange(n,dtype=np.int32)];parts=[X]
    for j,z in enumerate(heights):
        m=np.arange(n,dtype=np.int32);m[ids]=n+j*len(ids)+np.arange(len(ids));maps.append(m);parts.append(X[ids]+z*D[ids])
    XX=np.concatenate(parts);shell=[];wall=np.concatenate([faces[k] for k in layernames]);F=np.sort(wall,axis=1);a,b,c=F.T
    for j in range(3):
        l,u=maps[j],maps[j+1];A,B,C=u[a],u[b],u[c];a0,b0,c0=l[a],l[b],l[c]
        t=np.stack([np.c_[a0,b0,c0,C],np.c_[a0,b0,B,C],np.c_[a0,A,B,C]],axis=1)
        d=det(XX,t.reshape(-1,4)).reshape(-1,3);assert np.all(d[:,0]*d[:,1]<0) and np.all(d[:,0]*d[:,2]>0),('Folded prism split',j)
        shell.append(orient(XX,t.reshape(-1,4)))
    shell=np.concatenate(shell);top=maps[-1];external={k:v.copy() for k,v in faces.items() if k in layernames};core=[]
    for k in layernames:core.append(top[faces[k]])
    # The exposed sides of boundary-layer prisms are part of the outer planar patches.
    # Every edge of the layer union has one adjacent non-layer patch in the original surface.
    strip_owner={}
    for k,F0 in faces.items():
        if k in layernames:continue
        for e in edges(F0):strip_owner.setdefault(tuple(e),[]).append(k)
    for aa,bb in edges(wall):
        owners=strip_owner.get((int(aa),int(bb)),[]);assert len(owners)==1,('Unmatched layer edge',aa,bb,owners);k=owners[0]
        for j in range(3):
            l,u=maps[j],maps[j+1];external.setdefault(k,[]);external[k].extend([[l[aa],l[bb],u[bb]],[l[aa],u[aa],u[bb]]])
    return XX,faces,layernames,top,shell,external,core,heights

def plane_triangulate(XX,X,F,top):
    import triangle
    from matplotlib.path import Path as PolyPath
    lp=loops(edges(F));axes=np.argsort(np.ptp(X[np.unique(F)],axis=0))[-2:];fixed=np.setdiff1d(np.arange(3),axes)[0];const=X[F[0,0],fixed]
    # original surface patch is planar; move only boundary loops, then constrained triangulate.
    assert np.max(abs(XX[top[np.concatenate(lp)],fixed]-const))<1e-8
    lp=[top[a] for a in lp];poly=[XX[a][:,axes] for a in lp]
    def signed(p):return .5*np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
    idx=np.argsort([-abs(signed(p)) for p in poly]);lp=[lp[i] for i in idx];poly=[poly[i] for i in idx]
    for j in range(len(lp)):
        if signed(poly[j])<0:lp[j]=lp[j][::-1];poly[j]=poly[j][::-1]
    def path(p):return PolyPath(np.vstack([p,p[0]]))
    oldbd=np.unique(edges(F));inside=np.setdiff1d(np.unique(F),oldbd);uv=X[inside][:,axes];keep=path(poly[0]).contains_points(uv,radius=-.0005)
    holes=[]
    for p in poly[1:]:
        keep &= ~path(p).contains_points(uv,radius=.0005)
        # Body hole in the mirror plane is convex; its vertex mean lies inside.
        c=p.mean(0);assert path(p).contains_point(c);holes.append(c)
    ids=np.r_[np.concatenate(lp),inside[keep]];uv=XX[ids][:,axes];assert len(np.unique(ids))==len(ids)
    seg=[];off=0
    for a in lp:
        j=np.arange(len(a))+off;seg.extend(np.c_[j,np.roll(j,-1)]);off+=len(a)
    data=dict(vertices=uv,segments=np.array(seg,dtype=np.int32))
    if holes:data['holes']=np.array(holes)
    r=triangle.triangulate(data,'pYQ');assert 'triangles' in r and len(r['vertices'])==len(ids) and np.allclose(r['vertices'],uv,rtol=0,atol=1e-12),'Planar triangulator changed fixed vertices'
    T=ids[r['triangles']];assert np.array_equal(key(edges(T)),key(np.asarray([[a,b] for loop in lp for a,b in zip(loop,np.roll(loop,-1))]))),'Planar boundary mismatch'
    return T

def tetgen_core(XX,F,seed,work):
    # Compact the PLC; supply interior seeds to retain A6 far-field/wake refinement.
    used=np.unique(F);mp=np.full(len(XX),-1,np.int32);mp[used]=np.arange(len(used));V=np.concatenate([XX[used],seed]);T=mp[F];work.mkdir(parents=True,exist_ok=True);p=work/'core.poly'
    with p.open('w') as f:
        f.write(f'{len(V)} 3 0 0\n');np.savetxt(f,np.c_[np.arange(len(V)),V],fmt=['%d','%.17g','%.17g','%.17g'])
        f.write(f'{len(T)} 0\n')
        for a,b,c in T:f.write(f'1 0\n3 {a} {b} {c}\n')
        f.write('0\n0\n')
    for q in work.glob('core.1.*'):q.unlink()
    subprocess.run(['tetgen','-pYq2.0zM',str(p)],check=True)
    def read(name,cols):
        with (work/name).open() as f:
            header=f.readline().split();n=int(header[0]);a=np.loadtxt(f,max_rows=n,usecols=range(cols));return np.atleast_2d(a)
    nd=read('core.1.node',4);el=read('core.1.ele',5);order=np.argsort(nd[:,0]);nd=nd[order];nid=nd[:,0].astype(int);conn=np.searchsorted(nid,el[:,1:5].astype(int));P=nd[:,1:4]
    # Map fixed boundary coordinates exactly, independent of TetGen renumbering.
    d,j=cKDTree(P).query(XX[used]);assert np.max(d)<1e-10 and len(np.unique(j))==len(used),'TetGen lost interface vertices'
    new=np.setdiff1d(np.arange(len(P)),j);m=np.full(len(P),-1,np.int32);m[j]=used;m[new]=len(XX)+np.arange(len(new));Xnew=np.concatenate([XX,P[new]]);E=orient(Xnew,m[conn]);BF,_,_=boundary(E)
    assert np.array_equal(key(BF),key(F)),'TetGen altered PLC triangulation or produced missing facets';return Xnew,E

def mirror(X,E,faces):
    neg=np.flatnonzero(X[:,1]>1e-10);m=np.arange(len(X),dtype=np.int32);m[neg]=len(X)+np.arange(len(neg));Y=X[neg].copy();Y[:,1]*=-1;X=np.concatenate([X,Y]);E=np.concatenate([E,m[E][:,[0,2,1,3]]]);full={}
    for k,F in faces.items():
        if k=='mirror_plane':continue
        other={'body_side1':'body_side0','tunnel_side1':'tunnel_side0'}.get(k,k);full.setdefault(k,[]);full[k].append(F);full.setdefault(other,[]);full[other].append(m[F])
    full={k:np.concatenate(v) for k,v in full.items()};used=np.unique(E);r=np.full(len(X),-1,np.int32);r[used]=np.arange(len(used));return X[used],r[E],{k:r[v] for k,v in full.items()}

def write_vtk(path,X,E,layer):
    with path.open('wb') as f:
        f.write(f'# vtk DataFile Version 3.0\nA7 symmetric tet inflation\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS {len(X)} double\n'.encode());np.asarray(X,dtype='>f8').tofile(f)
        f.write(f'\nCELLS {len(E)} {5*len(E)}\n'.encode());np.asarray(np.c_[np.full(len(E),4),E],dtype='>i4').tofile(f)
        f.write(f'\nCELL_TYPES {len(E)}\n'.encode());np.full(len(E),10,dtype='>i4').tofile(f)
        f.write(f'\nCELL_DATA {len(E)}\nSCALARS inflation_layer int 1\nLOOKUP_TABLE default\n'.encode());np.asarray(layer,dtype='>i4').tofile(f);f.write(b'\n')

def quality(X,E):
    v=[]
    for i in range(0,len(E),50000):
        t=E[i:i+50000];P=X[t];D=det(X,t);longest=np.maximum.reduce([np.linalg.norm(P[:,a]-P[:,b],axis=1) for a in range(4) for b in range(a+1,4)])
        maxface=np.maximum.reduce([np.linalg.norm(np.cross(P[:,a]-P[:,b],P[:,c]-P[:,b]),axis=1) for a,b,c in LOCAL]);v.append(longest*maxface/D)
    return np.quantile(np.concatenate(v),[0,.5,.9,.99,1]).tolist()

def main():
    p=argparse.ArgumentParser();p.add_argument('--scale',type=float,default=1.4);p.add_argument('--height-mm',type=float,default=4.8);p.add_argument('--growth',type=float,default=1.2);p.add_argument('--threads',type=int,default=8);p.add_argument('--seed-stride',type=int,default=2);p.add_argument('--baseline',type=Path,default=Path('results/a6_adaptive_fgs_ur03_cont1000_20261210_110140_3177207/case.json'));p.add_argument('--potential',type=Path,default=Path('meshes/a4_ahmed25_s1.npz'));p.add_argument('--overwrite',action='store_true');a=p.parse_args();assert a.seed_stride>=1 and a.height_mm>0 and a.growth>=1
    assert shutil.which('tetgen'),'Install tetgen (sudo apt install tetgen)';import triangle
    out=Path('meshes/a7_ahmed25_sym3_y150.npz');case=Path('cases/a7_sym3_adaptive.case');out.parent.mkdir(exist_ok=True);case.parent.mkdir(exist_ok=True)
    if out.exists() and case.exists() and not a.overwrite:print('Retaining existing mesh and editable case',case);return
    cfg=json.loads(a.baseline.read_text());h=a.height_mm/1000;X,faces,vol=half_surface(a.scale,a.threads);XX,_,names,top,shell,exterior,core,heights=inflate(X,faces,h,a.growth)
    for k,F in faces.items():
        if k in names:continue
        T=plane_triangulate(XX,X,F,top);core.append(T);strips=np.asarray(exterior.get(k,[]),dtype=np.int32).reshape(-1,3);exterior[k]=np.concatenate([T,strips])
    core=np.concatenate(core);assert len(edges(core))==0,'Open core PLC'
    with np.load(cfg['mesh']) as old:
        Y=old['X'];# Conservative clearance from the inflated body and floor; core fills the gap itself.
        margin=2.5*heights[-1]+.002
        keep=(Y[:,1]>1e-5)&(Y[:,1]<YMAX-1e-5)&(Y[:,2]>heights[-1]+.002)&(Y[:,2]<ZMAX-1e-5)&(Y[:,0]>XMIN+1e-5)&(Y[:,0]<XMAX-1e-5)
        keep &= (Y[:,0]<-L-margin)|(Y[:,0]>margin)|(Y[:,1]>W/2+margin)|(Y[:,2]>G+H+margin)
        seed=Y[keep][::a.seed_stride].copy()
    print('HALF layer tets',len(shell),'core boundary triangles',len(core),'interior seeds',len(seed),'layer heights m',heights,flush=True)
    XX,Ec=tetgen_core(XX,core,seed,Path('meshes/a7_core_work'));E=np.concatenate([shell,Ec]);B,_,_=boundary(E);assert np.array_equal(key(B),key(np.concatenate(list(exterior.values())))),'Half mesh boundary mismatch';half_count=len(E)
    X,E,faces=mirror(XX,E,exterior);E=orient(X,E);B,own,opp=boundary(E);assert np.array_equal(key(B),key(np.concatenate(list(faces.values())))),'Full boundary mismatch';assert len(E)==2*half_count
    d=det(X,E);meshvol=d.sum()/6;assert abs(meshvol-2*vol)<.001,'Volume mismatch / possible overlapping layers';assert np.min(d)>0
    body=np.concatenate([v for k,v in faces.items() if k.startswith('body_')]);physical=np.concatenate([body,faces['ground']]);wall=np.concatenate([v for k,v in faces.items() if k not in ('inlet','outlet')]);U=40.;bc=np.zeros_like(X);inodes=np.unique(faces['inlet']);bc[inodes]=[U,0,0]
    # Fresh initial field; symmetrize interpolated A4 iteration-zero potential velocity.
    with np.load(a.potential) as old:Y=old['X'];u=old['initial_velocity'];tree=cKDTree(Y);v=np.empty_like(X)
    def interp(P):
        dist,idx=tree.query(P,k=4,workers=a.threads);w=1/np.maximum(dist,1e-12)**2;w/=w.sum(1,keepdims=True);return np.einsum('ij,ijk->ik',w,u[idx])
    for i in range(0,len(X),50000):
        sl=slice(i,i+50000);P=X[sl];Q=P.copy();Q[:,1]*=-1;w=interp(Q);w[:,1]*=-1;v[sl]=(interp(P)+w)/2
    v[inodes]=bc[inodes];v[X[:,1]==0,1]=0.;assert np.isfinite(v).all()
    # Actual centroid wall altitude and design y+ for each physical patch.
    bmap={tuple(t):(e,o) for t,e,o in zip(B,own,opp)};report={}
    for k,F in faces.items():
        if not (k.startswith('body_') or k=='ground'):continue
        eo=np.array([bmap[tuple(t)] for t in np.sort(F,axis=1)]);P=X[F];n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);area=np.linalg.norm(n,axis=1);n/=area[:,None];alt=abs(np.einsum('ij,ij->i',X[E[eo[:,0],eo[:,1]]]-P[:,0],n))/4
        report[k]={'faces':len(F),'centroid_mm':(1000*np.quantile(alt,[0,.1,.5,.9,1])).tolist(),'design_yplus_utau1p875':np.quantile(alt*1.875/1.5e-5,[0,.1,.5,.9,1]).tolist()}
    r=dict(tets=len(E),nodes=len(X),half_tets=half_count,layer_tets=2*len(shell),core_tets=2*len(Ec),layer_thicknesses_m=(h*a.growth**np.arange(3)).tolist(),min_det=float(d.min()),mesh_volume=float(meshvol),cad_volume=float(2*vol),patches=report)
    r['aspect_ratio_longest_edge_over_min_altitude']=quality(X,E)
    layer=np.tile(np.r_[np.repeat([1,2,3],len(shell)//3),np.zeros(len(Ec),np.int32)],2)
    assert len(layer)==len(E)
    r['reference_utau_m_s']=1.875;r['design_nu_m2_s']=1.5e-5
    write_vtk(out.with_suffix('.vtk'),X,E,layer)
    if len(E)>1400000:print('A7 NOTE: large mesh for 12 GB GPU; consider larger --scale or --seed-stride before running.',flush=True)
    # Full topology already audited; save only now.
    np.savez_compressed(out,X=X,E=E,wall_faces=wall,traction_faces=physical,turbulence_wall_faces=physical,body_faces=body,inlet_faces=faces['inlet'],outlet_faces=faces['outlet'],initial_velocity=v,inlet_velocity=bc,inflation_layer=layer,reference_area=W*H,reference_speed=U,body_length=L,slant_deg=25,**{'patch_'+k:f for k,f in faces.items() if k not in ('inlet','outlet')});out.with_suffix('.json').write_text(json.dumps(r,indent=2));print('A7 MESH PASS',json.dumps(r,indent=2),flush=True)
    cfg.update(mesh=str(out.resolve()),output='results/a7_sym3_adaptive',initialization='mesh',restart_checkpoint=None,outer_maxiter=1000,adaptive_geometry_refresh=100,pressure_relaxation=.3,archive_checkpoints=True,fixed_iterations=True,fixed_run_outputs=True,live_monitor=True,report_every=10,force_every=20,checkpoint_every=100,vtu_every=100)
    for k in ('potential_initial_file','inlet_speed'):cfg.pop(k,None)
    case.write_text(json.dumps(cfg,indent=2)+'\n');print('Editable case:',case,flush=True)
if __name__=='__main__':main()
