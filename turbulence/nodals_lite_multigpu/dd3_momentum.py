"""Frozen segregated momentum: fixed cross action, owned rows, local MCGS.
The global CSR is still a host setup/reference object, never a GPU allocation.
"""
import numpy as np
import time
from scipy.sparse import block_diag
from host_memory import colors_bounded

def predictor(both,ranks,A,G,rhs,u,p,uf,owner,cfg,repeat=1,audit=True):
    n=len(owner);nf=len(uf)//3;fixed=u.copy();fixed[uf]=0
    F=A[uf][:,uf].tocsr();diagmat=block_diag([F[j*nf:(j+1)*nf,j*nf:(j+1)*nf] for j in range(3)],format='csr')
    # Off-component terms are evaluated at the old outer state, NOT after each sweep.
    old=u[uf].copy();b=(rhs-A@fixed-G@p)[uf]-(F-diagmat)@old
    diagmat.eliminate_zeros();diagmat.sort_indices();d=diagmat.diagonal();assert np.all(d>0)
    dof_owner=owner[uf%n];owned=[np.flatnonzero(dof_owner==i) for i in (0,1)]
    halo=[np.setdiff1d(diagmat[v].indices,v) for v in owned];cols=[np.r_[v,h] for v,h in zip(owned,halo)]
    local=[diagmat[v][:,c].tocsr() for v,c in zip(owned,cols)];off=[];ids=[];send=[]
    for i,v in enumerate(owned):
        assert np.all(dof_owner[halo[1-i]]==i)
        # Symmetric structural adjacency, even if one numerical direction is zero.
        graph=local[i][:,:len(v)].copy();graph.data[:]=1;graph=(graph+graph.T).tocsr();graph.sort_indices()
        o,j=colors_bounded(graph,len(v));off.append(o);ids.append(j);send.append(np.searchsorted(v,halo[1-i]).astype(np.int32))
    info=both(ranks,'mom_setup',[(local[i],off[i],ids[i],send[i],d[owned[i]],b[owned[i]]) for i in (0,1)])
    sweeps=int(cfg['momentum_sweeps']);damp=float(cfg['momentum_damping']);assert sweeps>0 and 0<damp<=1
    def op(mode,arrs):return both(ranks,'mom_op',[(mode,arrs[i],damp) for i in (0,1)])
    empty=[np.empty(0),np.empty(0)]
    def combine(parts):
        x=np.empty_like(old)
        for v,a in zip(owned,parts):x[v]=a
        return x
    # Host oracle reproduces the exact local colour ordering and freezes remote values per sweep.
    host=old.copy();hist=[];r0=np.linalg.norm(b-diagmat@old);hist.append(float(r0))
    if audit:
        for s in range(sweeps):
            prev=host.copy()
            for i,v in enumerate(owned):
                x=prev[cols[i]].copy();f=b[v];di=d[v]
                for lo,hi in zip(off[i][:-1],off[i][1:]):
                    ii=ids[i][lo:hi];x[ii]+=damp*(f[ii]-local[i][ii]@x)/di[ii]
                host[v]=x[:len(v)]
            hist.append(float(np.linalg.norm(b-diagmat@host)))
    times=[];errs=[];res=[]
    for rep in range(repeat):
        t=time.perf_counter();h=op(0,[old[v] for v in owned])
        for s in range(sweeps):h=op(1,[h[1],h[0]])
        rr=op(2,[h[1],h[0]]);times.append(time.perf_counter()-t);x=combine(op(3,empty));true=float(np.linalg.norm(b-diagmat@x));dev=float(np.sqrt(sum(z[0] for z in rr)));err=float(np.linalg.norm(x-host)/max(np.linalg.norm(host),1e-300)) if audit else 0.;errs.append(err);res.append(true)
        assert np.isfinite(x).all() and err<1e-9 and abs(dev-true)<1e-9*max(true,r0,1e-30),(err,dev,true)
    both(ranks,'mom_release',[None,None]);pred=u.copy();pred[uf]=x
    # Single-domain colour schedule is a different iteration: compare residual, not field equality.
    if audit:
        g=diagmat.copy();g.data[:]=1;g=(g+g.T).tocsr();g.sort_indices();oo,jj=colors_bounded(g,len(old));single=old.copy()
        for s in range(sweeps):
            for lo,hi in zip(oo[:-1],oo[1:]):
                ii=jj[lo:hi];single[ii]+=damp*(b[ii]-diagmat[ii]@single)/d[ii]
    else:single=None
    out=dict(sweeps=sweeps,damping=damp,repeat=repeat,rank_setup=info,halo_dofs=list(map(len,halo)),initial_residual=float(r0),host_schedule_residual_history=hist,final_residual=true,device_residual=dev,relative_residual=float(true/max(r0,1e-300)),single_domain_mcgs_relative_residual=float(np.linalg.norm(b-diagmat@single)/max(r0,1e-300)) if audit else None,host_schedule_max_relative_error=max(errs) if audit else None,median_seconds=float(np.median(times)),logical_halo_bytes=8*(sweeps+1)*sum(map(len,halo)),device_host_halo_bytes=16*(sweeps+1)*sum(map(len,halo)),initial_owned_upload_bytes=8*len(old),final_owned_download_bytes=8*len(old),full_vector_transfers_inside_sweeps=0)
    if audit:print('DD3 momentum',out,flush=True)
    return pred,out
