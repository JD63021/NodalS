"""Import ASCII OpenFOAM tetra-only polyMesh; validate owner/neighbour and physical patches."""
import argparse,re,json,pathlib,numpy as np
from mesh_input import boundary

def body(p):
    s=re.sub(r'/\*.*?\*/|//[^\n]*','',p.read_text(),flags=re.S); s=s[s.index('}')+1:];m=re.match(r'\s*(\d+)\s*\(',s);return int(m[1]),s[m.end():s.rfind(')')]
def load(poly,inlet,outlet,wall):
    n,s=body(poly/'points');X=np.fromstring(s.replace('(',' ').replace(')',' '),sep=' ').reshape(n,3)
    n,s=body(poly/'faces');a=re.findall(r'(\d+)\s*\(([^()]*)\)',s);assert len(a)==n and all(int(k)==3 for k,_ in a),'all faces must be triangles';F=np.fromstring(' '.join(v for _,v in a),sep=' ',dtype=np.int32).reshape(n,3)
    def labels(name):
        n,s=body(poly/name);v=np.fromstring(s,sep=' ',dtype=np.int32);assert len(v)==n;return v
    own=labels('owner');nei=labels('neighbour');assert len(own)==len(F) and len(nei)<len(F);nc=max(own.max(),nei.max())+1
    cf=np.r_[own,nei];fv=np.concatenate((F,F[:len(nei)]));assert np.all(np.bincount(cf,minlength=nc)==4),'non-tet cell'
    pair=np.unique(np.column_stack((np.repeat(cf,3),fv.ravel())),axis=0);assert len(pair)==4*nc and np.all(np.bincount(pair[:,0])==4);E=pair[:,1].reshape(nc,4).astype(np.int32)
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);det=np.linalg.det(J);assert np.all(np.isfinite(det)&(det!=0));neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    _,s=body(poly/'boundary');patch={}
    for name,b in re.findall(r'([^\s{}]+)\s*\{([^{}]*)\}',s):
        start=int(re.search(r'startFace\s+(\d+)',b)[1]);cnt=int(re.search(r'nFaces\s+(\d+)',b)[1]);patch[name]=np.arange(start,start+cnt)
    assert set(patch)=={inlet,outlet,wall},f'Explicitly identify all patches: {list(patch)}';p={k:patch[v] for k,v in [('inlet',inlet),('outlet',outlet),('wall',wall)]};assert np.array_equal(np.sort(np.concatenate(list(p.values()))),np.arange(len(nei),len(F)))
    ext,_,_=boundary(E);assert np.array_equal(ext,np.unique(np.sort(F[len(nei):],axis=1),axis=0))
    # Confirm all internal faces and owner/neighbour membership against reconstructed cells.
    for c,face in [(own,F),(nei,F[:len(nei)])]:assert np.all((face[:,:,None]==E[c,None,:]).any(2))
    info={}; normals={}
    for k,ids in p.items():
        f=F[ids];a,b,c=X[f].transpose(1,0,2);av=np.cross(b-a,c-a)/2;av*=np.sign(np.einsum('ij,ij->i',av,X[f].mean(1)-X[E[own[ids]]].mean(1)))[:,None];area=np.linalg.norm(av,axis=1);n=av.sum(0);normals[k]=n/np.linalg.norm(n) if np.linalg.norm(n)>0 else n;info[k]={'patch':{'inlet':inlet,'outlet':outlet,'wall':wall}[k],'faces':len(f),'area':float(area.sum()),'centroid':np.average(X[f].mean(1),axis=0,weights=area).tolist(),'mean_outward_normal':normals[k].tolist(),'planarity':float(np.linalg.norm(n)/area.sum())}
    assert info['inlet']['planarity']>0.999,'nonplanar inlet: a single prescribed normal direction is not appropriate'
    info.update(cells=int(nc),nodes=len(X),volume=float(abs(det).sum()/6),bounds=[X.min(0).tolist(),X.max(0).tolist()],min_volume=float(abs(det).min()/6),wall_owner_cells=int(len(np.unique(own[p['wall']]))))
    return X,E,{k:F[v] for k,v in p.items()},own[:len(nei)],nei,own[p['wall']],-normals['inlet'],info

def main():
    p=argparse.ArgumentParser();p.add_argument('polyMesh',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);p.add_argument('--inlet',default='patch_1_0');p.add_argument('--outlet',default='patch_2_0');p.add_argument('--wall',default='patch_0_0');p.add_argument('--speed',type=float,default=1.);a=p.parse_args();X,E,F,own,nei,wown,di,info=load(a.polyMesh,a.inlet,a.outlet,a.wall);assert a.speed>0
    bc=np.zeros_like(X);bc[np.unique(F['inlet'])]=a.speed*di;u=bc.copy();a.output.parent.mkdir(parents=True,exist_ok=True);np.savez(a.output,X=X,E=E,**{k+'_faces':v for k,v in F.items()},inlet_velocity=bc,initial_velocity=u,inlet_direction=di,internal_owner=own,internal_neighbour=nei,wall_owner=wown);a.output.with_suffix('.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
if __name__=='__main__':main()
