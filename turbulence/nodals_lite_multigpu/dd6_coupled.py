"""Diagnostic coupled momentum predictor: fixed Picard matrix, right nodal-block scaling.
Use existing distributed FP64 BiCGStab, no new CUDA ABI. Host row-block scaling is temporary.
"""
import numpy as np
from scipy.sparse import coo_matrix
from dd6_rows import Rows, apply_q
from DD4 import distributed

def coupled_predictor(ranks,A,G,rhs,u,p,uf,owner,R,cfg,audit=False):
    nf=len(uf)//3
    F=A.restrict(uf,uf)
    old=u[uf].copy()
    residual=(rhs-A@u-G@p)[uf]
    # solve F R y = residual; R is the inverse of the RAW 3x3 nodal block.
    # R is block diagonal, shared by the two owner-row blocks; no global F CSR.
    ids=np.arange(nf)
    rr=np.broadcast_to(ids[:,None,None]+nf*np.arange(3)[None,:,None],R.shape)
    cc=np.broadcast_to(ids[:,None,None]+nf*np.arange(3)[None,None,:],R.shape)
    Rmat=coo_matrix((R.ravel(),(rr.ravel(),cc.ravel())),shape=F.shape).tocsr()
    T=Rows([(b@Rmat).tocsr() for b in F.blocks],F.owner,F.shape[1])
    del Rmat
    # Diagonal scaling within DD4 is retained. For exact raw block inverse,
    # the transformed nodal diagonal is one to roundoff.
    y,info=distributed(ranks,T,residual,np.zeros_like(old),F.owner,
                       cfg.get('momentum_rtol',.1),cfg.get('momentum_maxiter',150),1,audit=audit)
    dx=apply_q(R,y);pred=u.copy();pred[uf]=old+dx
    rn=float(np.linalg.norm(residual-F@dx));r0=float(np.linalg.norm(residual));ratio=rn/max(r0,1e-300)
    if not np.isfinite(ratio):raise RuntimeError('nonfinite coupled momentum residual')
    info.update(relative_residual=ratio,full_momentum_relative_residual=ratio,
                transformed_diagonal_min=float(T.diagonal().min()),transformed_diagonal_max=float(T.diagonal().max()),
                scaled_operator_bytes=T.bytes,met=ratio<=cfg.get('momentum_rtol',.1))
    return pred,info
