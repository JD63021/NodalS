#!/usr/bin/env python3
"""Re-cut the original 40-sector mesh with exact D20 symmetry, no new vertices."""
import argparse, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('original',type=Path);ap.add_argument('--outdir',type=Path,default=Path(__file__).resolve().parent);args=ap.parse_args()
root=args.outdir;root.mkdir(parents=True,exist_ok=True)
lines=args.original.read_text().splitlines();i=lines.index('$Nodes');n=int(lines[i+1]);nodes=lines[i+2:i+2+n];assert all(int(s.split()[0])==j for j,s in enumerate(nodes,1));xyz=np.array([list(map(float,s.split()[1:])) for s in nodes]);j=lines.index('$Elements');ne=int(lines[j+1]);old=np.array([[int(x)-1 for x in s.split()[-4:]] for s in lines[j+2:j+2+ne] if s.split()[1]=='4'],dtype=np.int64)
N=40; NR=6; NX=72; ns=1+N*NR;assert len(xyz)==(NX+1)*ns and len(old)==95040
R=.0889/2;D=2*R;L=50*D;NU=1.460735e-5;U=1e6*NU/D
angles=np.arange(N)*2*np.pi/N;section=xyz[:ns,:2];radii=np.linalg.norm(section[1::N],axis=1);assert np.allclose(section[1:].reshape(NR,N,2),radii[:,None,None]*np.stack([np.cos(angles),np.sin(angles)],axis=1)[None,:,:]);assert np.allclose(xyz[:,:2],np.tile(section,(NX+1,1)));assert np.allclose(xyz[:,2],np.repeat(xyz[::ns,2],ns))
def ring(r,i):return 1+r*N+i%N
tri=[]
for i in range(N):tri.append((0,ring(0,i),ring(0,i+1)))
for r in range(NR-1):
    for i in range(N):
        a,b,c,d=ring(r,i),ring(r,i+1),ring(r+1,i+1),ring(r+1,i)
        if i%2==0:tri.extend([(a,b,c),(a,c,d)])
        else:tri.extend([(a,b,d),(b,c,d)])
tri=np.array(tri,dtype=np.int64)
# Ordering by radial level and angular parity is invariant under even rotations
# and reflections i -> 2k-i. Every triangle has distinct ranks, so all shared
# prism side diagonals agree, including at the circumferential seam.
rank=np.r_[-1,np.repeat(2*np.arange(NR),N)+np.tile(np.arange(N)%2,NR)]
order=np.take_along_axis(tri,np.argsort(rank[tri],axis=1),axis=1)
assert np.all(np.diff(rank[order],axis=1)>0)
tets=[]
for k in range(NX):
    for a,b,c in order+k*ns:
        A,B,C=a+ns,b+ns,c+ns;tets.extend([(a,b,c,C),(a,b,B,C),(a,A,B,C)])
tets=np.array(tets,dtype=np.int64);p=xyz[tets];det=np.einsum('ij,ij->i',np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),p[:,3]-p[:,0]);flip=det<0;tets[flip,2],tets[flip,3]=tets[flip,3].copy(),tets[flip,2].copy();det=abs(det);assert det.min()>1e-18 and len(tets)==len(old)
counts=Counter();owners={}
for loc in [(0,1,2),(0,1,3),(0,2,3),(1,2,3)]:
    for ti,face in enumerate(tets[:,loc]):
        key=tuple(sorted(face));counts[key]+=1;owners[key]=ti
assert max(counts.values())==2
bd={1:[],2:[],3:[]}
for face,count in counts.items():
    if count==1:
        p=xyz[list(face)];tag=1 if np.all(p[:,2]==0) else 2 if np.all(p[:,2]==L) else 3
        if tag==3:assert np.allclose(np.linalg.norm(p[:,:2],axis=1),R)
        bd[tag].append(face)
assert len(bd[1])==len(bd[2])==len(tri)==440 and len(bd[3])==2*N*NX
assert abs(det.sum()/6-N*R**2*np.sin(2*np.pi/N)*L/2)<1e-12
# Connectivity audit using unique packed unordered tetrahedron IDs (15 bits/node).
assert n<2**15
def packed(t):
    a=np.sort(t,axis=1).astype(np.uint64)
    return a[:,0]|(a[:,1]<<15)|(a[:,2]<<30)|(a[:,3]<<45)
def audit(t):
    ref=np.sort(packed(t));assert len(np.unique(ref))==len(t)
    result={}
    for kind,sgn in [('rotation',1),('reflection',-1)]:
        match=[]
        for k in range(N):
            perm=np.r_[0,1+np.repeat(np.arange(NR)*N,N)+np.tile((sgn*np.arange(N)+k)%N,NR)]
            tt=t//ns*ns+perm[t%ns];q=packed(tt);idx=np.searchsorted(ref,q);match.append(int(np.count_nonzero((idx<len(ref))&(ref[np.minimum(idx,len(ref)-1)]==q))))
        result[kind+'_exact_sector_offsets']=[i for i,v in enumerate(match) if v==len(t)]
        result[kind+'_matching_tet_counts']=match
    return result
before=audit(old);after=audit(tets)
assert after['rotation_exact_sector_offsets']==list(range(0,N,2)) and after['reflection_exact_sector_offsets']==list(range(0,N,2))
wall=np.array(bd[3]);wp=xyz[wall];normal=np.cross(wp[:,1]-wp[:,0],wp[:,2]-wp[:,0]);normal/=np.linalg.norm(normal,axis=1)[:,None];cent=xyz[tets[[owners[tuple(w)] for w in wall]]].mean(axis=1);dist=abs(np.einsum('ij,ij->i',cent-wp.mean(axis=1),normal));f=.013
for _ in range(100): f=1/(-2*np.log10(2.51/(1e6*np.sqrt(f))))**2
y=dist*U*np.sqrt(f/8)/NU;assert np.allclose(y,150,atol=1e-8,rtol=0)
# Original inlet velocities preserved exactly; check flux on re-cut inlet.
profile=np.loadtxt(args.original.with_name('PIPE50_ANALYTIC_INLET.csv'),delimiter=',',skiprows=1);assert profile.shape[0]==ns and np.array_equal(profile[:,:3],xyz[:ns]);assert np.all(profile[:,3:5]==0)
face=np.array(bd[1]);pp=xyz[face];area=np.linalg.norm(np.cross(pp[:,1]-pp[:,0],pp[:,2]-pp[:,0]),axis=1)/2;bulk=np.dot(area,profile[face,5].mean(axis=1))/area.sum();assert abs(bulk/U-1)<1e-12
out=root/'PIPE50_GLOBALSYM_Y150.msh'
with out.open('w') as g:
    g.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n4\n2 1 "inlet"\n2 2 "outlet"\n2 3 "wall"\n3 4 "fluid"\n$EndPhysicalNames\n$Nodes\n'+str(n)+'\n'+'\n'.join(nodes)+'\n$EndNodes\n$Elements\n'+str(len(tets)+sum(map(len,bd.values())))+'\n');i=0
    for tag,faces in bd.items():
        for face in faces:
            i+=1;g.write(f'{i} 2 2 {tag} {tag} '+' '.join(str(v+1) for v in face)+'\n')
    for tet in tets:
        i+=1;g.write(f'{i} 4 2 4 4 '+' '.join(str(v+1) for v in tet)+'\n')
    g.write('$EndElements\n')
report=dict(original_symmetry=before,new_symmetry=after,vertices=n,tets=len(tets),identical_vertex_coordinates=True,axial_intervals=NX,radial_layers=NR,wall_sectors=N,inlet_faces=len(bd[1]),outlet_faces=len(bd[2]),wall_faces=len(bd[3]),min_volume=float(det.min()/6),total_volume=float(det.sum()/6),first_centroid_yplus_min=float(y.min()),first_centroid_yplus_max=float(y.max()),first_centroid_yplus_mean=float(y.mean()),first_centroid_distance_m=float(dist.mean()),first_radial_layer_thickness_m=float(R-radii[-2]),radial_thicknesses_m=(-np.diff(np.r_[R,radii[-2::-1],0])).tolist(),inlet_bulk_m_s=float(bulk),inlet_area_m2=float(area.sum()),sha256=hashlib.sha256(out.read_bytes()).hexdigest())
(root/'GLOBALSYM_MESH_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
