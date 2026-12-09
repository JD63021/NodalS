import pathlib,sys,ctypes as ct,numpy as np
from scipy.sparse import csr_matrix,bmat,coo_matrix
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from run_pipe import ROOT,Desc,P,arr,ptr,desc
from cached_amg import pattern,structure,align
lib=ct.CDLL(str(ROOT/'build/libsimple.so'));lib.simple_block_schur.argtypes=[Desc,P,P,ct.c_int,Desc,P,P,P,ct.c_int]
rng=np.random.default_rng(42);n=31;nf=23
mask=rng.random((n,nf))<.25
bx=[]
for _ in range(3):
 x=csr_matrix(rng.normal(size=mask.shape)*mask);bx.append(x)
B=bmat([bx],format='csr');J=rng.normal(size=(nf,3,3));H=J@J.transpose(0,2,1)+np.eye(3)*.3;C0=rng.normal(size=(n,n));C=csr_matrix(C0@C0.T);graph=(structure(pattern(bx[0],bx[0].T))+structure(C)).tocsr();graph.sort_indices();rows=arr(np.repeat(np.arange(n,dtype=np.int32),np.diff(graph.indptr)),np.int32);c=align(C,graph);msg=ct.create_string_buffer(1024)
for mode in ('diagonal','block'):
 h=H.copy() if mode=='block' else H*np.eye(3);ix=np.arange(nf);qr=np.broadcast_to((ix[:,None,None]+nf*np.arange(3)[None,:,None]),h.shape);qc=np.broadcast_to((ix[:,None,None]+nf*np.arange(3)[None,None,:]),h.shape);Q=coo_matrix((h.ravel(),(qr.ravel(),qc.ravel())),shape=(3*nf,3*nf)).tocsr();ref=C+B@Q@B.T;out=np.zeros(graph.nnz);keep=[];xyz=arr(np.concatenate([v.data for v in bx]));h=arr(h);status=lib.simple_block_schur(desc(bx[0],keep),ptr(xyz),ptr(h),nf,desc(c,keep),ptr(rows),ptr(out),msg,1024);assert not status,msg.value;S=csr_matrix((out,graph.indices,graph.indptr),shape=graph.shape);err=np.linalg.norm((S-ref).toarray())/np.linalg.norm(ref.toarray());sym=np.max(abs((S-S.T).toarray()));print('direct Schur',mode,'relative',err,'symmetry abs',sym);assert err<1e-12 and sym<1e-12
print('PASS direct Schur vs SciPy')
