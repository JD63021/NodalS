"""Import linear-tet Gmsh ASCII MSH 2.2. Physical face names must be wall/inlet/outlet (case insensitive)."""
import argparse,numpy as np,pathlib
from mesh_input import boundary

def read_msh(path):
    with open(path) as f:
        sections={}
        for line in f:
            line=line.strip()
            if not line.startswith('$') or line.startswith('$End'):continue
            name=line[1:];rows=[]
            for row in f:
                if row.strip()=='$End'+name:break
                rows.append(row.strip())
            sections[name]=rows
    fmt=sections['MeshFormat'][0].split()
    if fmt[:2]!=['2.2','0']:raise ValueError('Require ASCII MSH 2.2 (gmsh -format msh2)')
    tags={}
    for line in sections['PhysicalNames'][1:]:
        dim,num,name=line.split(maxsplit=2)
        if dim=='2':tags[int(num)]=name.strip('"').lower()
    points=[];ids={}
    for line in sections['Nodes'][1:]:
        a,*b=line.split();ids[int(a)]=len(points);points.append(list(map(float,b)))
    X=np.asarray(points);E=[];F={k:[] for k in ('wall','inlet','outlet')}
    for line in sections['Elements'][1:]:
        a=list(map(int,line.split()));typ,nt=a[1:3];nodes=[ids[i] for i in a[3+nt:]]
        if typ==4:E.append(nodes)
        elif typ==2:
            name=tags.get(a[3]) if nt else None
            if name in F:F[name].append(nodes)
        elif typ in (5,6,7,11,12,13,14,17,18,19,29,30,31,92,93):raise ValueError('Only first-order tetrahedral volume cells supported')
    E=np.asarray(E,np.int32);F={k:np.asarray(v,np.int32).reshape(-1,3) for k,v in F.items()}
    if E.ndim!=2 or E.shape[1]!=4 or not all(len(v) for v in F.values()):raise ValueError('Missing tetrahedra or named boundary tags')
    if len(np.unique(E))!=len(X):raise ValueError('Unused nodes; remove them before importing')
    ext,_,_=boundary(E); tagged=np.concatenate(list(F.values()));
    if set(map(tuple,np.sort(tagged,axis=1)))!=set(map(tuple,ext)) or len(tagged)!=len(ext):raise ValueError('Boundary tags must cover each exterior face exactly once')
    return X,E,F

def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--velocity',type=float,nargs=3,required=True,metavar=('UX','UY','UZ'));a=p.parse_args();X,E,F=read_msh(a.input);u=np.tile(a.velocity,(len(X),1));bc=np.zeros_like(u);ii=np.unique(F['inlet']);bc[ii]=u[ii];path=pathlib.Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);np.savez(path,X=X,E=E,wall_faces=F['wall'],inlet_faces=F['inlet'],outlet_faces=F['outlet'],inlet_velocity=bc,initial_velocity=u);print('Imported',len(E),'tetrahedra',len(X),'nodes', {k:len(v) for k,v in F.items()})
if __name__=='__main__':main()
