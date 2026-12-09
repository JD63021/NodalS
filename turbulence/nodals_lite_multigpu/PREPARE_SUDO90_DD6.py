#!/usr/bin/env python3
"""Gmsh half-domain Delaunay -> exact full reflection, audited DD6 NPZ and z-partition."""
import argparse,json,subprocess,tempfile,shutil
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from mesh_input import boundary
from vtu_output import write_vtu
ROOT=Path(__file__).resolve().parent; AS=ROOT/'sudo90'; D=.104; R=D/2; RC=.208; U=8.7; NU=1.508e-5
KEY=np.dtype([('a','i4'),('b','i4'),('c','i4')])
def key(a): return np.ascontiguousarray(np.sort(a,axis=1),dtype=np.int32).view(KEY).ravel()
def read_half(path):
    with open(path) as f:
        s=f.read().splitlines()
    assert s[s.index('$MeshFormat')+1].split()[:2]==['2.2','0']
    j=s.index('$Nodes'); n=int(s[j+1]); rows=[v.split() for v in s[j+2:j+2+n]]; idx={int(v[0]):i for i,v in enumerate(rows)}; x=np.array([list(map(float,v[1:])) for v in rows]); j=s.index('$Elements'); n=int(s[j+1]); E=[]; F={1:[],2:[],3:[],5:[]}
    for l in s[j+2:j+2+n]:
        r=list(map(int,l.split())); t,nt=r[1:3]; v=[idx[i] for i in r[3+nt:]]
        if t==4: assert r[3]==4; E.append(v)
        elif t==2: F[r[3]].append(v)
        elif t not in (1,15): raise ValueError('Not pure linear tet mesh')
    e=np.asarray(E,np.int32); f={k:np.asarray(v,np.int32).reshape(-1,3) for k,v in F.items()}; assert len(e) and all(len(v) for v in f.values());return x,e,f

def mirror(x,e,f):
    # Only nodes on the explicitly labelled symmetry surface may be merged.
    seam=np.unique(f[5]); on=np.zeros(len(x),bool);on[seam]=True
    assert np.max(abs(x[seam,2]))<1e-8 and np.min(x[:,2])>-1e-8
    assert np.all(x[~on,2]>1e-10), 'unexpected nodes on symmetry plane'
    x=x.copy();x[seam,2]=0; ext=x[~on].copy();ext[:,2]*=-1
    m=np.arange(len(x),dtype=np.int32);m[~on]=len(x)+np.arange(len(ext),dtype=np.int32)
    X=np.concatenate((x,ext));E=np.concatenate((e,m[e]));F={k:np.concatenate((f[k],m[f[k]])) for k in (1,2,3)}; part=np.repeat(np.arange(2,dtype=np.int32),len(e));return X,E,F,part

def audit(X,E,F,part):
    det=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1));assert np.all(np.isfinite(det)&(abs(det)>1e-18));neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1];
    faces,ow,opp=boundary(E); tagged=np.concatenate(list(F.values()));assert np.array_equal(np.sort(key(tagged)),key(faces)), 'exterior tags incomplete/duplicated'
    w=F[3]; wi=np.searchsorted(key(faces),key(w));wo=ow[wi];W=X[w];av=np.cross(W[:,1]-W[:,0],W[:,2]-W[:,0]);area=np.linalg.norm(av,axis=1)/2;n=av/(2*area[:,None]);d=np.abs(np.einsum('ij,ij->i',X[E[wo]].mean(1)-W.mean(1),n));assert np.all(d>0)
    f=.02
    for _ in range(100): f=(-2*np.log10(2.51/(60000*np.sqrt(f))))**-2
    yp=d*U*np.sqrt(f/8)/NU
    def fa(k):
        v=X[F[k]];return np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)/2
    ai,ao=fa(1),fa(2);assert np.max(abs(X[F[1],0]+5*D))<1e-8 and np.max(abs(X[F[2],1]-RC-15*D))<1e-8
    v=X[np.unique(w)];x,y,z=v.T;rad=np.where(x<0,np.hypot(y,z),np.where(y>RC,np.hypot(x-RC,z),np.hypot(np.hypot(x,y-RC)-RC,z)));assert np.max(abs(rad-R))<5e-6,'wall tagging or CAD mismatch'
    vol=abs(det).sum()/6;assert abs(vol/(np.pi*R**2*(20*D+np.pi*RC/2))-1)<.03
    assert max(abs(ai.sum()/(np.pi*R**2)-1),abs(ao.sum()/(np.pi*R**2)-1))<.03
    info=dict(cells=len(E),nodes=len(X),inlet_faces=len(F[1]),outlet_faces=len(F[2]),wall_faces=len(w),volume_m3=float(vol),inlet_area_m2=float(ai.sum()),nominal_utau_m_s=float(U*np.sqrt(f/8)),nominal_centroid_yplus_area_mean=float(np.average(yp,weights=area)),nominal_centroid_yplus_percentiles=dict(zip(['min','p10','p50','p90','max'],map(float,np.quantile(yp,[0,.1,.5,.9,1])))),wall_area_fraction_yplus_below_30=float(area[yp<30].sum()/area.sum()),cells_per_rank=np.bincount(part).tolist(),wall_faces_per_rank=np.bincount(part[wo]).tolist())
    return info,ai,wo,opp[wi],n

def save(X,E,F,part,info,ai,wo,wopp,wn):
    # Preserve the historical 1/7 law's integrated P1 inlet flux, rather than nodal arithmetic mean.
    q0=json.loads((AS/'reference/inlet_flux.json').read_text())['historical_powerlaw_flux_m3_s'];ids=np.unique(F[1]);r=np.linalg.norm(X[ids,1:3],axis=1);speed=np.maximum(1-r/R,0)**(1/7);speed[np.abs(r-R)<1e-10]=0;bc=np.zeros_like(X);bc[ids,0]=speed
    # Original Delaunay preparer lifted entirely zero inlet faces by a tiny positive value.
    bad=F[1][bc[F[1],0].mean(1)<=0];bc[np.unique(bad),0]=1e-10
    q=float(ai@bc[F[1],0].mean(1));assert q>0;bc*=q0/q;assert abs(float(ai@bc[F[1],0].mean(1))-q0)<1e-12*q0
    # All internal face owner pairs, for partition tools; vectorized grouping.
    loc=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]]);ff=key(E[:,loc].reshape(-1,3));order=np.argsort(ff,kind='stable');s=ff[order];eq=s[1:]==s[:-1];assert not np.any(eq[:-1]&eq[1:]);o=order[:-1][eq]//4;n=order[1:][eq]//4
    nodes=[np.unique(E[part==i]) for i in (0,1)];shared=np.intersect1d(*nodes);owner=np.ones(len(X),np.int32);owner[nodes[0]]=0;assert np.all(np.bincount(part,minlength=2)>0)
    for rank in (0,1):
        cells=np.flatnonzero(part==rank);q=(part[o]==rank)&(part[n]==rank);adj=coo_matrix((np.ones(q.sum()),(o[q],n[q])),shape=(len(E),len(E))).tocsr()[cells][:,cells];assert connected_components(adj,directed=False,return_labels=False)==1
    info.update(inlet_flux_m3_s=q0,discrete_bulk_m_s=q0/ai.sum(),actual_Re=q0/ai.sum()*D/NU,shared_nodes=len(shared),cut_faces=int(np.sum(part[o]!=part[n])),zero_flux_faces_lifted=len(bad))
    stem='sudo90_delaunay_y50';m=ROOT/'meshes'/stem;p=ROOT/'partition'/stem;m.parent.mkdir(exist_ok=True);p.parent.mkdir(exist_ok=True)
    np.savez(m.with_suffix('.npz'),X=X,E=E,inlet_faces=F[1],outlet_faces=F[2],wall_faces=F[3],inlet_velocity=bc,initial_velocity=bc.copy(),internal_owner=o,internal_neighbour=n,wall_owner=wo)
    np.savez(p.with_suffix('.npz'),cell_partition=part,node_owner=owner,shared_nodes=shared)
    m.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n');z=np.zeros(len(X));write_vtu(p.with_suffix('.vtu'),X,E,np.zeros_like(X),z,z,np.ones(len(X)),z,wo,wopp,wn,False,part);print(json.dumps(info,indent=2));print('READY',m.with_suffix('.npz'))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--h',type=float,default=.006);ap.add_argument('--target',type=float,default=50);ap.add_argument('--trials',type=int,default=3);ap.add_argument('--half-msh',type=Path,help='use existing tagged upper-half mesh, no Gmsh needed');a=ap.parse_args();assert a.h>0 and a.target>0 and a.trials>0
    h=a.h;best=None
    with tempfile.TemporaryDirectory() as d:
        for i in range(1 if a.half_msh else a.trials):
            path=a.half_msh or Path(d)/f'half_{i}.msh'
            if not a.half_msh:
                if not shutil.which('gmsh'): raise SystemExit('Gmsh CLI not found. Install: sudo apt install gmsh')
                subprocess.run(['gmsh',str(AS/'half_delaunay.geo'),'-3','-format','msh2','-setnumber','h',str(h),'-nt','8','-o',str(path),'-v','2'],check=True)
            X,E,F,part=mirror(*read_half(path));ret=audit(X,E,F,part);info=ret[0];y=info['nominal_centroid_yplus_area_mean'];err=abs(y/a.target-1);info.update(target_centroid_yplus=a.target,gmsh_edge_size_m=None if a.half_msh else h)
            print('trial',i+1,'h',h,'cells',len(E),'area-weighted nominal y+',y,flush=True)
            if best is None or err<best[0]:best=(err,X,E,F,part,*ret)
            if err<=.12: break
            h=float(np.clip(h*a.target/y,.002,.025))
    err,*args=best
    if err>.20: print('WARNING: target missed by >20%; inspect audit before running.')
    save(*args)
if __name__=='__main__':main()
