"""Matching hot pipe, steel annulus, and cold annulus; independent flow numbering."""
import numpy as np
from pathlib import Path
from laminar_mesh import generate
from run_cht_t6 import shell
from run_temperature import facegeom
from run_solid_t5 import orient
LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])

def faces(E):
    f,k=np.unique(np.sort(E[:,LOCAL].reshape(-1,3),axis=1),axis=0,return_counts=True)
    if np.max(k)>2:raise ValueError('nonmanifold mesh')
    return f[k==1]

def fluid(X,E,axis,D,U,power):
    nodes=np.unique(E);ids=np.full(len(X),-1,int);ids[nodes]=np.arange(len(nodes));x=X[nodes];e=orient(x,ids[E]);f=faces(e);s=x@axis;lo=s.min();hi=s.max();I=f[np.isclose(s[f],lo).all(1)];O=f[np.isclose(s[f],hi).all(1)];W=f[~(np.isclose(s[f],lo).all(1)|np.isclose(s[f],hi).all(1))];r=np.linalg.norm(x[:,:2],axis=1);ri=r.min();ro=r.max();d=np.minimum(r-ri,ro-r) if ri>1e-10 else ro-r;v=np.maximum(d/d.max(),.035)**(1/power);a,_=facegeom(x,I);v*=U*a.sum()/np.dot(a,v[I].mean(1));u=v[:,None]*axis;bc=np.zeros_like(u);bc[np.unique(I)]=u[np.unique(I)];zs=np.unique(s);sections=np.array([np.flatnonzero(np.isclose(s,z,atol=1e-10,rtol=0)) for z in zs]);
    # Every plane has same cross-section numbering via common original node ordering.
    # Sort by x,y to be independent of radial layer numbering.
    sections=np.array([j[np.lexsort((np.round(x[j,1],12),np.round(x[j,0],12)))] for j in sections]);loc=np.full(len(x),-1,int);loc[sections[0]]=np.arange(sections.shape[1]);tri=loc[I];area=facegeom(x,I)[0]
    if np.any(tri<0) or not np.allclose(x[sections][:,:,:2],x[sections[0],:2]):raise ValueError('section map mismatch')
    return dict(X=x,E=e.astype(np.int32),wall_faces=W.astype(np.int32),inlet_faces=I.astype(np.int32),outlet_faces=O.astype(np.int32),initial_velocity=u,inlet_velocity=bc,inlet_direction=axis,section_nodes=sections,section_tri=tri,section_area=area,section_s=zs-lo,axis=axis,diameter=D),nodes

def make(c,out):
    out=Path(out);D=float(c['inner_diameter_m']);R=D/2;th=float(c['wall_thickness_m']);gap=float(c['annulus_gap_m']);ns=int(c['solid_radial_cells']);nc=int(c['cold_radial_cells']);L=float(c['length_m']);generate(out/'pipe_seed.npz',int(c['hot_nr']),int(c['nz']),D,L/D);m=dict(np.load(out/'pipe_seed.npz'));X,E,region,*_=shell(m,th+gap,ns+nc);nf=len(m['X']);ne=len(m['E']);r=np.linalg.norm(X[:,:2],axis=1);rr=np.linspace(R,R+th+gap,ns+nc+1);target=np.r_[np.linspace(R,R+th,ns+1),np.linspace(R+th,R+th+gap,nc+1)[1:]]
    for a,b in zip(rr[1:],target[1:]):
        j=(np.arange(len(X))>=nf)&np.isclose(r,a,atol=1e-10,rtol=0);X[j,:2]*=b/a
    r=np.linalg.norm(X[:,:2],axis=1);Es=E[ne:][np.max(r[E[ne:]],axis=1)<=R+th+1e-10];Ec=E[ne:][np.max(r[E[ne:]],axis=1)>R+th+1e-10];Eh=E[:ne];assert len(Es)+len(Ec)+len(Eh)==len(E)
    parts=[];maps=[]
    for name,ee,axis,dh in [('hot',Eh,np.array([0.,0.,1.]),D),('cold',Ec,np.array([0.,0.,-1. if c['arrangement']=='counterflow' else 1.]),2*gap)]:
        p=c[name];U=p['Re']*p['nu']/dh;mm,nodes=fluid(X,ee,axis,dh,U,p.get('inlet_power',7.));np.savez(out/(name+'.npz'),**mm);parts.append(mm);maps.append(nodes)
    sn=np.unique(Es);mp=np.full(len(X),-1,int);mp[sn]=np.arange(len(sn));Xs=X[sn];Es=orient(Xs,mp[Es]).astype(np.int32);sf=faces(Es);sfkey={tuple(sorted(sn[f])):f for f in sf};interface=[]
    for mm,nodes in zip(parts,maps):
        W=mm['wall_faces'];ix=[];sw=[]
        for i,f in enumerate(W):
            k=tuple(sorted(nodes[f]));
            if k in sfkey:
                ix.append(i);sw.append(mp[nodes[f]])
        ix=np.asarray(ix,np.int32);sw=np.asarray(sw,np.int32)
        if len(ix)==0 or not np.array_equal(mm['X'][W[ix]],Xs[sw]):raise ValueError('interface matching failed')
        interface.append((ix,sw))
    h,cold=interface;rad=np.linalg.norm(Xs[sf][:,:,:2],axis=2);iswall=np.isclose(rad,R).all(1)|np.isclose(rad,R+th).all(1)
    if iswall.sum()!=len(h[0])+len(cold[0]):raise ValueError('solid interface incomplete')
    np.savez(out/'solid.npz',X=Xs,E=Es,hot_wall_ids=h[0],hot_solid_faces=h[1],cold_wall_ids=cold[0],cold_solid_faces=cold[1]);print('T9 mesh tets',len(Eh),len(Es),len(Ec),'interface faces',len(h[0]),len(cold[0]),flush=True)
    return parts[0],parts[1],dict(np.load(out/'solid.npz'))
