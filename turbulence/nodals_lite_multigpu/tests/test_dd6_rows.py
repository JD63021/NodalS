"""Independent SciPy oracle for owner-row FEM routing, nodal blocks and Schur.
Only this small verification creates a complete CSR reference."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.sparse import coo_matrix,block_diag,csr_matrix
from DD3 import globalize
from dd6_rows import assemble,nodal_blocks,schur,apply_q
from mesh_input import boundary
from native import Native,ElementParams
from nodal_blocks import native_inverse
backend=sys.argv[1] if len(sys.argv)>1 else 'cpu'
m=np.load(pathlib.Path(__file__).resolve().parents[1]/'meshes/rotated.npz');X=m['X'];E=m['E'].copy();neg=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1))<0;E[neg,1:3]=E[neg,1:3][:,::-1];n=len(X)
f,ow,opp=boundary(E);keys=lambda z:np.ascontiguousarray(np.sort(z,axis=1),dtype=np.int32).view(np.dtype([('a','i4'),('b','i4'),('c','i4')])).ravel();wi=np.searchsorted(keys(f),keys(m['wall_faces']));mask=np.zeros(len(E),np.int32);np.bitwise_or.at(mask,ow[wi],1<<opp[wi]);u=m['initial_velocity'].copy();k=np.full(n,.00375);nut=np.full(n,1e-5);par=ElementParams(2e-5,1,1,1,1)
order=np.argsort(X[E].mean(1)[:,1],kind='stable');cells=[np.sort(order[:len(E)//2]),np.sort(order[len(E)//2:])];nodes=[np.unique(E[c]) for c in cells];owner=np.ones(n,np.int32);owner[nodes[0]]=0;con=[[] for _ in range(5)];rhs=np.zeros(3*n)
for c,v in zip(cells,nodes):
    nat=Native(X[v],np.searchsorted(v,E[c]).astype(np.int32),mask[c],par,backend,np.zeros((len(c),27)),True,persistent=False,compact=False,fast_interior=2,compact_walls=True,host_lean=True,host_threads=0);mm,rr,_=nat.flow(np.ascontiguousarray(u[v].T).ravel(),nut[v],k[v]);vv=np.concatenate([v+j*n for j in range(3)]);rhs[vv]+=rr
    for j,(row,col) in enumerate(((vv,vv),(v,vv),(v,vv),(vv,v),(v,v))):con[j].append((mm[j],row,col))
nat=Native(X,E,mask,par,backend,np.zeros((len(E),27)),True,persistent=False,compact=False,fast_interior=2,compact_walls=True,host_lean=True,host_threads=0);ref,fr,_=nat.flow(np.ascontiguousarray(u.T).ravel(),nut,k)
rows=[assemble(con[j],np.tile(owner,3) if j in (0,3) else owner,3*n if j in (0,1,2) else n) for j in range(5)]
def rel(a,b):return np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300)
for name,a,b in zip('ABDGC',rows,ref):
    err=max(np.linalg.norm((v-b[i]).data)/max(np.linalg.norm(b[i].data),1e-300) for i,v in zip(a.ids,a.blocks));print(name,'owner-row error',err);assert err<1e-10
assert rel(rhs,fr)<1e-10
free=np.setdiff1d(np.arange(n),np.unique(m['inlet_faces']));uf=np.concatenate([free+j*n for j in range(3)]);nf=len(free);H=nodal_blocks(rows[0],free,n);refH=np.array([[np.asarray(ref[0][free+i*n,free+j*n]).ravel() for j in range(3)] for i in range(3)]).transpose(2,0,1);assert rel(H,refH)<1e-10
qi,_=native_inverse(nat.sol,H);Q=qi[1];Qref=np.linalg.inv((refH+refH.transpose(0,2,1))*.5);print('inverse relative',rel(Q,Qref));assert rel(Q,Qref)<1e-9
ix=np.arange(nf);qr=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,:,None],Qref.shape);qc=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,None,:],Qref.shape);Qmat=coo_matrix((Qref.ravel(),(qr.ravel(),qc.ravel())),shape=(3*nf,3*nf)).tocsr();B=rows[1].restrict(np.arange(n),uf);S=schur(rows[4],B,Q);Sref=ref[4]+ref[1][:,uf]@Qmat@ref[1][:,uf].T;Sref=(Sref+Sref.T)*.5
err=max(np.linalg.norm((v-Sref[i]).data)/max(np.linalg.norm(Sref[i].data),1e-300) for i,v in zip(S.ids,S.blocks));print('Schur row error',err);assert err<1e-9
x=np.random.default_rng(21).normal(size=n);err=rel(apply_q(Q,B.transpose_mv(x)),Qmat@(ref[1][:,uf].T@x));print('correction parity',err);assert err<1e-9
print('PASS DD6 owner-row routing and Schur against original frozen FEM')
