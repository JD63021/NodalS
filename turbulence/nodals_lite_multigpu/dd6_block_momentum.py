"""Full coupled additive nodal MCGS; owned component-major rows, node colors."""
import time
import numpy as np
from scipy.sparse import coo_matrix
from host_memory import colors_bounded

def block_predictor(both,ranks,A,G,rhs,u,p,uf,owner,R,cfg,audit=False):
    nf=len(uf)//3;fixed=u.copy();fixed[uf]=0
    F=A.restrict(uf,uf);old=u[uf].copy();b=(rhs-A@fixed-G@p)[uf]
    owned_nodes=[np.flatnonzero(owner[uf[:nf]]==i) for i in (0,1)]
    owned=[np.concatenate([v+a*nf for a in range(3)]) for v in owned_nodes]
    halo=[np.setdiff1d(F[v].indices,v) for v in owned]
    cols=[np.r_[v,h] for v,h in zip(owned,halo)]
    local=[F[v][:,c].tocsr() for v,c in zip(owned,cols)]
    off=[];ids=[];send=[]
    for i,v in enumerate(owned_nodes):
        m=len(v);assert m>0
        q=local[i][:,:3*m].tocoo();rr=q.row%m;cc=q.col%m
        graph=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(m,m)).tocsr();graph=(graph+graph.T).tocsr();graph.sort_indices()
        o,j=colors_bounded(graph,m);off.append(o);ids.append(j)
        s=np.searchsorted(owned[i],halo[1-i]);assert np.array_equal(owned[i][s],halo[1-i]);send.append(s.astype(np.int32))
    sweeps=int(cfg['momentum_sweeps']);damp=float(cfg['momentum_damping']);assert sweeps>0 and 0<damp<=1
    def op(mode,arrs):return both(ranks,'mom_op',[(mode,arrs[i],damp) for i in (0,1)])
    r0=float(np.linalg.norm(b-F@old));orig=(rhs-A@u-G@p)[uf];rhs_error=float(np.linalg.norm((b-F@old)-orig)/max(np.linalg.norm(orig),1e-300))
    host=old.copy();hist=[r0]
    if audit:
        for s in range(sweeps):
            prev=host.copy()
            for i,v in enumerate(owned_nodes):
                m=len(v);x=prev[cols[i]].copy();f=b[owned[i]]
                for lo,hi in zip(off[i][:-1],off[i][1:]):
                    ix=ids[i][lo:hi];rows=np.concatenate([ix+a*m for a in range(3)])
                    r=(f[rows]-local[i][rows]@x).reshape(3,len(ix)).T
                    x[rows]+=damp*np.einsum('iab,ib->ia',R[v[ix]],r).T.ravel()
                host[owned[i]]=x[:3*m]
            hist.append(float(np.linalg.norm(b-F@host)))
    info=both(ranks,'mom_block_setup',[(local[i],off[i],ids[i],send[i],R[owned_nodes[i]].ravel(),b[owned[i]]) for i in (0,1)])
    try:
        t=time.perf_counter();h=op(0,[old[v] for v in owned])
        for s in range(sweeps):h=op(1,[h[1],h[0]])
        rr=op(2,[h[1],h[0]]);elapsed=time.perf_counter()-t
        x=np.empty_like(old)
        for v,z in zip(owned,op(3,[np.empty(0),np.empty(0)])):x[v]=z
        true=float(np.linalg.norm(b-F@x));dev=float(np.sqrt(sum(z[0] for z in rr)));err=float(np.linalg.norm(x-host)/max(np.linalg.norm(host),1e-300)) if audit else None
        if not np.isfinite(x).all() or (audit and err>1e-9) or abs(dev-true)>1e-8*max(true,r0,1e-30):raise RuntimeError(f'coupled MCGS audit {err} {dev} {true}')
    finally:both(ranks,'mom_release',[None,None])
    pred=u.copy();pred[uf]=x
    result=dict(strategy='coupled_mcgs',schedule='additive',sweeps=sweeps,damping=damp,rank_setup=info,initial_residual=r0,final_residual=true,device_residual=dev,relative_residual=true/max(r0,1e-300),rhs_relative_error=rhs_error,host_schedule_max_relative_error=err,host_schedule_residual_history=hist,median_seconds=elapsed,operator_bytes=F.bytes,device_host_halo_bytes=16*(sweeps+1)*sum(map(len,halo)),full_vector_transfers_inside_sweeps=0)
    if audit:print('DD6 coupled MCGS audit',result,flush=True)
    return pred,result
