"""Independent P1/P1 PSPG Stokes reference; not the native NodalS solver."""
import numpy as np
from scipy.sparse import coo_matrix,bmat
from scipy.sparse.linalg import spsolve
from test_cpu_generalized_components import cfg,g,port,X,E
N=len(X);nu=cfg['nu'];rho=cfg['density'];grad=g['grad'];vol=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1))/6
rows=np.repeat(E,4,axis=1).ravel();cols=np.tile(E,(1,4)).ravel()
blocks=[]
for a in range(3):
    row=[]
    for b in range(3):
        m=grad[:,:,b,None]*grad[:,None,:,a]-2/3*grad[:,:,a,None]*grad[:,None,:,b]
        if a==b:m=m+np.einsum('eia,eja->eij',grad,grad)
        row.append(coo_matrix(((nu*vol[:,None,None]*m).ravel(),(rows,cols)),shape=(N,N)).tocsr())
    blocks.append(row)
A=bmat(blocks,format='csr')
G=bmat([[coo_matrix((np.broadcast_to(-vol[:,None,None]*grad[:,:,a,None]/4,(len(E),4,4)).ravel(),(rows,cols)),shape=(N,N)).tocsr()] for a in range(3)],format='csr')
# P1 viscous strong residual vanishes cellwise. A positive pressure-gradient
# stabilization supplies the equal-order Stokes pressure block.
h=vol**(1/3);tau=h*h/(12*nu)
C=coo_matrix(((tau[:,None,None]*vol[:,None,None]*np.einsum('eia,eja->eij',grad,grad)).ravel(),(rows,cols)),shape=(N,N)).tocsr()
D=G.T.tocsr();uf=g['uf'];bc=g['bc'].T.ravel();H=bmat([[A[uf][:,uf],G[uf]],[D[:,uf],-C]],format='csc')
def solve(pa,pb):
    cfg['boundaries']['out_a']['pressure_Pa']=pa;cfg['boundaries']['out_b']['pressure_Pa']=pb
    rhs=np.r_[(port.pressure_rhs(rho)-A@bc)[uf],-D@bc]
    sol=spsolve(H,rhs);res=np.linalg.norm(H@sol-rhs)/max(np.linalg.norm(rhs),1e-30)
    U=bc.copy();U[uf]=sol[:len(uf)];U=U.reshape(3,N).T;p=sol[len(uf):]
    q=port.diagnostics(U,p,rho);balance=abs(sum(x['flow_m3_s'] for x in q.values()))/(-sum(q[k]['flow_m3_s'] for k in port.inlets))
    assert res<1e-10 and balance<1e-10
    return U,p,q,res,balance
u0,p0,q0,r0,b0=solve(0.,0.)
u1,p1,q1,r1,b1=solve(5.,-5.)
u2,p2,q2,r2,b2=solve(19.,9.)
assert q1['out_a']['flow_m3_s']<q0['out_a']['flow_m3_s'] and q1['out_b']['flow_m3_s']>q0['out_b']['flow_m3_s']
erru=np.linalg.norm(u2-u1)/np.linalg.norm(u1);errp=np.max(abs(p2-p1-14/rho));assert erru<1e-10 and errp<1e-8
print('PASS: independent stabilized P1/P1 Stokes direct solve, nonzero pressure changes outlet flow split, common pressure shift invariance')
print('equal-pressure outlets Q:',q0['out_a']['flow_m3_s'],q0['out_b']['flow_m3_s'])
print('unequal-pressure outlets Q:',q1['out_a']['flow_m3_s'],q1['out_b']['flow_m3_s'])
print('linear relative residual',r1,'global mass imbalance',b1,'velocity shift relative',erru,'pressure shift max error kinematic',errp)
