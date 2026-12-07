#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
import json, math, hashlib, csv
from scipy.optimize import nnls, brentq
import numpy as np
ROOT=Path(__file__).resolve().parent
D=.0889; R=D/2; NU=1.460735e-5; RE=10000000; U=RE*NU/D
f=.013
for _ in range(100): f=1/(-2*math.log10(2.51/(RE*math.cos(math.pi/40)*math.sqrt(f))))**2
ut=U*math.sqrt(f/8); visc=NU/ut
N=40; NX=43; NR=10; L=50*D
cos=math.cos(math.pi/N)
# Ten geometrically graded bands, from wall to axis.
levels=np.array([0.,600.])
h=600*visc/cos
q=brentq(lambda q: h*sum(q**np.arange(NR))-R,1.,5.)
thickness=h*q**np.arange(NR)
radii=(R-np.r_[0.,np.cumsum(thickness)[:-1]])[::-1]
assert np.all(thickness>0) and np.isclose(thickness.sum(),R)
# Mild axial grading with exact mesh planes at 20,30,40,45,50D.
blocks=[(0,10,11),(10,20,9),(20,30,8),(30,40,7),(40,45,4),(45,50,4)]
axial=np.r_[0.,np.concatenate([np.linspace(a*D,b*D,n+1)[1:] for a,b,n in blocks])]
assert len(axial)==NX+1
angles=np.arange(N)*2*math.pi/N
section=np.vstack([np.zeros((1,2)),np.concatenate([r*np.c_[np.cos(angles),np.sin(angles)] for r in radii])]); ns=len(section)
def ring(j,i): return 1+j*N+i%N
tri=[]
for i in range(N): tri.append((0,ring(0,i),ring(0,i+1)))
for j in range(len(radii)-1):
    for i in range(N):
        a,b,c,d=ring(j,i),ring(j,i+1),ring(j+1,i+1),ring(j+1,i)
        if i%2==0: tri.extend([(a,b,c),(a,c,d)])
        else: tri.extend([(a,b,d),(b,c,d)])
tri=np.array(tri,dtype=int)
xyz=np.column_stack([np.repeat(axial,ns),np.tile(section,(NX+1,1))])
rank=np.r_[-1,np.repeat(2*np.arange(NR),N)+np.tile(np.arange(N)%2,NR)]
order=np.take_along_axis(tri,np.argsort(rank[tri],axis=1),axis=1)
assert np.all(np.diff(rank[order],axis=1)>0)
tets=[]
for k in range(NX):
    for a,b,c in order+k*ns:
        A,B,C=a+ns,b+ns,c+ns
        tets.extend([(a,b,c,C),(a,b,B,C),(a,A,B,C)])
tets=np.array(tets,dtype=int)
p=xyz[tets]; det=np.einsum('ij,ij->i',np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),p[:,3]-p[:,0]); flip=det<0
tets[flip,2],tets[flip,3]=tets[flip,3].copy(),tets[flip,2].copy(); det=abs(det)
assert det.min()>1e-18
counts=Counter(); owners={}
for loc in [(0,1,2),(0,1,3),(0,2,3),(1,2,3)]:
    for ti,face in enumerate(tets[:,loc]):
        key=tuple(sorted(face)); counts[key]+=1; owners[key]=ti
assert max(counts.values())==2
bd={1:[],2:[],3:[]}
for face,n in counts.items():
    if n==1:
        p=xyz[list(face)]; tag=1 if np.all(p[:,0]==0) else 2 if np.all(p[:,0]==L) else 3
        if tag==3: assert np.allclose(np.linalg.norm(p[:,1:],axis=1),R)
        bd[tag].append(face)
assert len(bd[1])==len(bd[2])==len(tri) and len(bd[3])==2*N*NX
wall=np.array(bd[3]); wp=xyz[wall]; normals=np.cross(wp[:,1]-wp[:,0],wp[:,2]-wp[:,0]); normals/=np.linalg.norm(normals,axis=1)[:,None]
cent=xyz[tets[[owners[tuple(w)] for w in wall]]].mean(axis=1)
y=np.abs(np.einsum('ij,ij->i',cent-wp.mean(axis=1),normals))/visc
assert np.allclose(y,150,rtol=0,atol=1e-9)
vol=det.sum()/6; polyarea=N*R**2*math.sin(2*math.pi/N)/2
assert abs(vol-polyarea*L)<1e-12
out=ROOT/'PIPE50_GLOBALSYM_RE10M_Y150.msh'
with out.open('w') as g:
    g.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n4\n2 1 "inlet"\n2 2 "outlet"\n2 3 "wall"\n3 4 "fluid"\n$EndPhysicalNames\n$Nodes\n'+str(len(xyz))+'\n')
    for i,p in enumerate(xyz,1): g.write(f'{i} {p[1]:.17g} {p[2]:.17g} {p[0]:.17g}\n')
    g.write(f'$EndNodes\n$Elements\n{len(tets)+sum(map(len,bd.values()))}\n'); i=0
    for tag,faces in bd.items():
        for face in faces:
            i+=1; g.write(f'{i} 2 2 {tag} {tag} '+ ' '.join(str(v+1) for v in face)+'\n')
    for tet in tets:
        i+=1; g.write(f'{i} 4 2 4 4 '+ ' '.join(str(v+1) for v in tet)+'\n')
    g.write('$EndElements\n')
report=dict(axial_direction="+z",radial_growth_ratio=q,radial_thickness_wall_to_axis_m=thickness.tolist(),radial_interface_nominal_yplus=(np.r_[0.,np.cumsum(thickness)]*cos/visc).tolist(),tetrahedra=len(tets),vertices=len(xyz),axial_intervals=NX,wall_sectors=N,section_triangles=len(tri),inlet_faces=len(bd[1]),outlet_faces=len(bd[2]),wall_faces=len(wall),diameter_m=D,length_m=L,reference_Re=RE*cos,nominal_Re=RE,bulk_m_s=U,nu=NU,reference_f_Darcy=f,reference_utau_m_s=ut,viscous_length_m=visc,layer_interface_yplus=levels.tolist(),layer_interface_normal_m=(levels*visc).tolist(),samples_yplus=[5,25,50,100,300],samples_m=(np.array([5,25,50,100,300])*visc).tolist(),wall_centroid_yplus_min=float(y.min()),wall_centroid_yplus_mean=float(y.mean()),wall_centroid_yplus_max=float(y.max()),min_tet_volume_m3=float(det.min()/6),total_volume_m3=float(vol),polygon_area_m2=polyarea,polygon_area_relative_to_circle=polyarea/(math.pi*R**2),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),positive_volumes=True,exact_boundary_coverage=True,nonmanifold_faces=0)
(ROOT/'GLOBALSYM_RE10M_Y150_MESH_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))

def spalding(yplus):
    lo=np.zeros_like(yplus);hi=np.full_like(yplus,40.)
    for _ in range(60):
        u=(lo+hi)/2; a=.4*u; F=u+np.exp(-.4*5.5)*(np.expm1(a)-a-a*a/2-a*a*a/6)
        lo=np.where(F<yplus,u,lo);hi=np.where(F>=yplus,u,hi)
    return (lo+hi)/2
nodes,weights=np.polynomial.legendre.leggauss(16);nodes=(nodes+1)/2;weights=weights/2
s,t=np.meshgrid(nodes,nodes,indexing='ij');w=(weights[:,None]*weights[None,:]*(1-s)).ravel();bary=np.c_[1-s.ravel()-(1-s.ravel())*t.ravel(),s.ravel(),(1-s.ravel())*t.ravel()]
# Monotone radial L2 projection using equal-radius groups.
radius=np.linalg.norm(section,axis=1)
rr,group=np.unique(np.round(radius,12),return_inverse=True)
ng=len(rr); M=np.zeros((ng,ng));rhs=np.zeros(ng);areas=[]
for tt in tri:
    pp=section[tt];jac=abs(np.linalg.det(np.stack([pp[1]-pp[0],pp[2]-pp[0]]))); ar=jac/2;areas.append(ar)
    coords=bary@pp;target=ut*spalding(np.maximum(0,R-np.linalg.norm(coords,axis=1))/visc)
    g=group[tt]; np.add.at(M,(g[:,None],g[None,:]),ar/12*(np.ones((3,3))+np.eye(3)))
    np.add.at(rhs,g,jac*bary.T@(w*target))
chol=np.linalg.cholesky(M);C=np.triu(np.ones((ng,ng)))
d,_=nnls(chol.T@C,np.linalg.solve(chol,rhs),maxiter=100*ng)
coef=C@d;vel=coef[group];areas=np.array(areas);A=areas.sum();flux=np.dot(areas,vel[tri].mean(axis=1));vel*=U*A/flux
assert np.min(vel)>=0 and np.max(np.diff(coef))<1e-10
# Native only reads velocity; k and omega included for strict CSV schema.
k=1.5*(.05*U)**2; omega=math.sqrt(k)/(.09**.25*.07*D)
with (ROOT/'PIPE50_GLOBALSYM_RE10M_Y150_INLET.csv').open('w',newline='') as g:
    cw=csv.writer(g,lineterminator='\n');cw.writerow('x_m,y_m,z_m,Ux_m_s,Uy_m_s,Uz_m_s,k_m2_s2,omega_1_s'.split(','))
    for p,u in zip(xyz[:ns],vel):cw.writerow([format(float(v),'.17g') for v in [p[1],p[2],p[0],0,0,u,k,omega]])

np.savez(ROOT/'GLOBALSYM_RE10M_Y150_SECTION.npz', xy=section, tri=tri)
edge2=sum(np.sum((xyz[tets[:,a]]-xyz[tets[:,b]])**2,axis=1) for a,b in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)])
quality=12*(det/2)**(2/3)/edge2
report.update(mean_ratio_quality_min=float(quality.min()),mean_ratio_quality_median=float(np.median(quality)), axial_step_min_m=float(np.diff(axial).min()), axial_step_max_m=float(np.diff(axial).max()), core_growth_ratio=q, inlet_bulk_m_s=float(np.dot(areas,vel[tri].mean(axis=1))/A), inlet_flux_m3_s=float(np.dot(areas,vel[tri].mean(axis=1))), inlet_center_velocity_m_s=float(vel[0]), inlet_wall_velocity_m_s=float(vel[-N:].mean()))
(ROOT/'GLOBALSYM_RE10M_Y150_MESH_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
print('FINAL AUDIT',json.dumps(report,indent=2))

# Audit actual centroid wall distance against nearest polygon side plane.
# For a straight convex regular polygon this is the minimum plane distance.
centers=xyz[tets].mean(axis=1)
face_normals=np.c_[np.cos(angles+math.pi/N),np.sin(angles+math.pi/N)]
yc=(R*cos-(centers[:,1:]@face_normals.T).max(axis=1))/visc
# Ring indices: 0=axis, 1=inner ring, NR=physical wall.
ringids=np.where(tets%ns==0,0,1+(tets%ns-1)//N)
bands=NR-ringids.max(axis=1)
report['radial_bands']=[]
for i in range(NR):
    v=yc[bands==i]
    report['radial_bands'].append(dict(layer=i+1,thickness_mm=float(thickness[i]*1000),interface_outer_yplus=float(np.r_[0.,np.cumsum(thickness)][i]*cos/visc),interface_inner_yplus=float(np.r_[0.,np.cumsum(thickness)][i+1]*cos/visc),centroid_min=float(v.min()),centroid_mean=float(v.mean()),centroid_max=float(v.max()),tet_count=int(len(v))))
report['minimum_quality_radial_bands']=[float(quality[bands==i].min()) for i in range(NR)]
(ROOT/'GLOBALSYM_RE10M_Y150_MESH_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
print('FINAL LAYER AUDIT',json.dumps(report['radial_bands'],indent=2))

# Exact connectivity symmetry, independent of coordinate roundoff.
assert len(xyz)<2**15
def packed(t):
    a=np.sort(t,axis=1).astype(np.uint64)
    return a[:,0]|(a[:,1]<<15)|(a[:,2]<<30)|(a[:,3]<<45)
ref=np.sort(packed(tets));assert len(np.unique(ref))==len(tets)
for kind,sgn in [('rotation',1),('reflection',-1)]:
    exact=[]
    for k in range(N):
        perm=np.r_[0,1+np.repeat(np.arange(NR)*N,N)+np.tile((sgn*np.arange(N)+k)%N,NR)]
        if np.array_equal(np.sort(packed(tets//ns*ns+perm[tets%ns])),ref): exact.append(k)
    assert exact==list(range(0,N,2)),(kind,exact)
    report[kind+'_exact_sector_offsets']=exact
report['first_wall_centroid_distance_m']=float(y.mean()*visc)
report['hydraulic_diameter_m']=D*cos
report['monolithic_unknowns']=3*(len(xyz)+len(counts))+len(tets)
assert len(tets)==98040 and abs(report['inlet_bulk_m_s']/U-1)<1e-12
profile=np.loadtxt(ROOT/'PIPE50_GLOBALSYM_RE10M_Y150_INLET.csv',delimiter=',',skiprows=1)
assert np.array_equal(profile[:,:3],xyz[:ns][:,[1,2,0]])
(ROOT/'GLOBALSYM_RE10M_Y150_MESH_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS: D20 exact connectivity symmetry, inlet XYZ and flux; monolithic unknowns',report['monolithic_unknowns'])
