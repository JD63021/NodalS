"""Laplace potential with inlet flux, natural wall, outlet phi=0.
Project element gradients by volume-lumped P1 mass; strong inlet override.
This is an initializer, not a divergence-free BF3 projection or a pressure solve.
"""
import numpy as np
from scipy.sparse import coo_matrix
from types import SimpleNamespace
from dd6_rows import assemble
from dd6_workers import pressure

def initialize(X,E,cells,nodes,owner,ip,op,inlet,u,ranks,a,cfg):
    n=len(X);outlet=np.unique(op[1]);fixed=np.zeros(n,bool);fixed[outlet]=True;free=np.flatnonzero(~fixed);con=[];rhs=np.zeros(n)
    # g maps nodal phi to its constant tetrahedral gradient.
    def geo(ec):
        J=(X[ec[:,1:]]-X[ec[:,:1]]).transpose(0,2,1);vol=np.linalg.det(J)/6;assert np.all(vol>0);g=np.empty((len(ec),4,3));g[:,1:]=np.linalg.inv(J);g[:,0]=-g[:,1:].sum(1);return vol,g
    for c,v in zip(cells,nodes):
        ec=E[c];vol,g=geo(ec);local=np.searchsorted(v,ec);val=vol[:,None,None]*np.einsum('eia,eja->eij',g,g);M=coo_matrix((val.ravel(),(np.broadcast_to(local[:,:,None],val.shape).ravel(),np.broadcast_to(local[:,None,:],val.shape).ravel())),shape=(len(v),len(v))).tocsr();con.append((M,v,v))
    # Laplace weak form K phi = integral q * dphi/dn; inward inlet -> negative flux.
    flux=np.einsum('ij,ij->i',u[ip[1]].mean(1),ip[3]);np.add.at(rhs,ip[1].ravel(),np.repeat(ip[2]*flux/3,3));K=assemble(con,owner,n);del con
    Ar=K.restrict(free,free);opts=SimpleNamespace(devices=a.devices,overlap=a.overlap,rtol=cfg.get('potential_rtol',1e-8),maxiter=cfg.get('potential_maxiter',1000));phi=np.zeros(n);phi[free],info=pressure(ranks,Ar,rhs[free],owner[free],opts)
    if info['true_relative_residual']>opts.rtol:raise RuntimeError(f'Potential flow tolerance missed: {info["true_relative_residual"]}; increase potential_maxiter')
    num=np.zeros((n,3));den=np.zeros(n)
    for c in cells:
        ec=E[c];vol,g=geo(ec);vel=np.einsum('ei,eia->ea',phi[ec],g);np.add.at(num,ec.ravel(),np.repeat(vol[:,None]*vel/4,4,axis=0));np.add.at(den,ec.ravel(),np.repeat(vol/4,4))
    z=num/den[:,None];z[inlet]=u[inlet];assert np.all(np.isfinite(z));info.update(method='Laplace potential, lumped P1 gradient projection, prescribed inlet restored',projected_outlet_flux=float(np.sum(op[2]*np.einsum('ij,ij->i',z[op[1]].mean(1),op[3]))),prescribed_inlet_flux=float(np.sum(ip[2]*flux)),max_speed=float(np.linalg.norm(z,axis=1).max()));return z,phi,info
