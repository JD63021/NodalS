import numpy as np, itertools as it, argparse, time, json
from scipy.sparse import bmat
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay
from numpy.polynomial.legendre import leggauss
from mms import scatter

def mesh(nr,nz,L):
    xy=[[0.,0.]]
    for j in range(1,nr+1):
        theta=np.arange(8*j)*2*np.pi/(8*j)
        xy.extend(np.c_[.5*j/nr*np.cos(theta),.5*j/nr*np.sin(theta)])
    xy=np.array(xy); tri=np.sort(Delaunay(xy).simplices,axis=1); ns=len(xy)
    t=xy[tri]; v=t[:,1]-t[:,0]; w=t[:,2]-t[:,0]; area=np.abs(v[:,0]*w[:,1]-v[:,1]*w[:,0])/2
    z=np.linspace(0,L,nz+1); X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(z,ns)]; E=[]
    for j in range(nz):
        a,b,c=(tri+j*ns).T; A,B,C=a+ns,b+ns,c+ns
        E.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
    return X,np.concatenate(E),xy,tri,area,z

def run(nr,nz,L,Re,gd=1.,supg=1.,pspg=1.,profile='plug'):
    nu=1/Re; X,E,xy,tri,area,z=mesh(nr,nz,L); ns=len(xy); npnt=len(X)
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); neg=np.linalg.det(J)<0; E[neg,1:3]=E[neg,1:3][:,::-1]; J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); V=np.linalg.det(J)/6; I=np.linalg.inv(J); g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),I); metric=np.einsum('eai,eaj->eij',I,I); g2=np.sum(I.sum(1)**2,axis=1); metric2=np.sum(metric**2,axis=(1,2)); gg=np.einsum('eia,eja->eij',g,g)
    # Four symmetric degree-2 quadrature points; nonlinear tau evaluated at each point.
    a=(5+3*np.sqrt(5))/20; b=(5-np.sqrt(5))/20; N=np.full((4,4),b); np.fill_diagonal(N,a); wt=V[:,None]*np.full(4,.25)
    U=np.concatenate([E+a*npnt for a in range(3)],axis=1); rad=np.linalg.norm(xy,axis=1); wall=np.tile(np.isclose(rad,.5),(nz+1)); inlet=X[:,2]==0; bd=wall|inlet
    uf=np.concatenate([np.where(~bd)[0]+a*npnt for a in range(3)]); pf=np.arange(npnt); free=np.r_[uf,3*npnt+pf]
    # Open outlet: zero natural total traction; pressure is not pinned since outlet fixes gauge.
    bc=np.zeros(4*npnt); inletval=(rad<.5-1e-10).astype(float) if profile=='plug' else 2*(1-(2*rad)**2); inletval[np.isclose(rad,.5)]=0
    flux=lambda v: float(np.sum(area*v[tri].mean(1)))
    inletval*=area.sum()/flux(inletval); bc[2*npnt:2*npnt+ns]=inletval
    B=scatter(-V[:,None,None]*g.transpose(0,2,1).reshape(-1,1,12)/4,E,U,npnt,3*npnt)
    def assemble(x):
        wind=np.einsum('qi,eia->eqa',N,x[:3*npnt].reshape(3,-1).T[E]); adv=np.einsum('eqa,eja->eqj',wind,g); tm=1/np.sqrt(36*nu**2*metric2[:,None]+np.einsum('eqa,eab,eqb->eq',wind,metric,wind)); tc=1/(tm*g2[:,None]); ma=np.einsum('eq,qi,eqj->eij',wt,N,adv); sa=np.einsum('eq,eqi,eqj->eij',wt*tm*supg,adv,adv); gdv=np.sum(wt*tc*gd,axis=1); A=np.zeros((len(E),12,12)); D=np.zeros((len(E),4,12)); G=np.zeros((len(E),12,4))
        for a in range(3):
            ia=slice(4*a,4*a+4); D[:,:,ia]=-np.einsum('eq,ei,eqj->eij',wt*tm*pspg,g[:,:,a],adv); G[:,ia,:]=np.einsum('eq,eqi,ej->eij',wt*tm*supg,adv,g[:,:,a])
            for c in range(3):
                ic=slice(4*c,4*c+4); A[:,ia,ic]=nu*V[:,None,None]*(g[:,:,c,None]*g[:,None,:,a]-(2/3)*g[:,:,a,None]*g[:,None,:,c])+gdv[:,None,None]*g[:,:,a,None]*g[:,None,:,c]
                if a==c: A[:,ia,ic]+=nu*V[:,None,None]*gg+ma+sa
        C=scatter(np.sum(wt*tm*pspg,axis=1)[:,None,None]*gg,E,E,npnt,npnt); A=scatter(A,U,U,3*npnt,3*npnt); D=B+scatter(D,E,U,npnt,3*npnt); G=B.T+scatter(G,U,E,3*npnt,npnt)
        return bmat([[A,G],[D,-C]],format='csr')
    x=bc.copy(); hist=[]; start=time.perf_counter()
    # Initial wind: axially uniform parabolic field; prescribed inlet untouched.
    initial=np.tile(2*(1-(2*rad)**2),(nz+1)); init=2*npnt+np.where(~bd)[0]; x[init]=initial[~bd]
    for k in range(1,81):
        H=assemble(x); rhs=-(H@bc)[free]; Lsys=H[free][:,free].tocsc(); y=splu(Lsys).solve(rhs); delta=np.linalg.norm(y-x[free])/max(np.linalg.norm(y),1e-30); x[free]+=.8*(y-x[free]); hist.append([k,float(delta),float(np.linalg.norm(Lsys@y-rhs)/np.linalg.norm(rhs))]);
        if k%5==0: print(f'nr={nr} nz={nz} it={k} delta={delta:.3e}',flush=True)
        if delta<1e-9: break
    H=assemble(x); res=np.linalg.norm((H@x)[free])/np.linalg.norm((H@bc)[free]); u=x[:3*npnt].reshape(3,-1).T; p=x[3*npnt:]; uz=u[:,2].reshape(-1,ns); pp=p.reshape(-1,ns); pmean=np.array([flux(v)/area.sum() for v in pp]); Q=np.array([flux(v) for v in uz]); hp=32*nu; # D=Ub=1
    def slope(lo,hi):
        mask=(z>=lo)&(z<=hi); return -float(np.polyfit(z[mask],pmean[mask],1)[0])
    sl=slope(.4*L,.8*L); sl2=slope(.5*L,.9*L); div=np.einsum('eia,eia->e',g,u[E]);
    mid=np.argmin(abs(z-.7*L)); triN=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    rq=np.linalg.norm(np.einsum('qi,eid->eqd',triN,xy[tri]),axis=-1); uexact=2*(1-(2*rq)**2); uh=np.einsum('qi,ei->eq',triN,uz[mid][tri]); er=np.sqrt(np.sum(area[:,None]/3*(uh-uexact)**2)/np.sum(area[:,None]/3*uexact**2));
    data=dict(nr=nr,nz=nz,L=L,Re=Re,nu=nu,tets=len(E),nodes=npnt,dofs=len(x),cross_area=float(area.sum()),inlet_max=float(inletval.max()),iterations=k,delta=float(delta),residual=float(res),seconds=time.perf_counter()-start,dp_HP=hp*L,dp_total=float(pmean[0]-pmean[-1]),slope_HP=hp,slope_40_80=sl,slope_50_90=sl2,slope_error_pct=100*(sl/hp-1),slope_50_90_error_pct=100*(sl2/hp-1),centerline=float(uz[mid,0]),section_z=float(z[mid]),profile_rel_L2=float(er),max_flux_error_pct=float(100*np.max(abs(Q/Q[0]-1))),outlet_flux_error_pct=float(100*(Q[-1]/Q[0]-1)),div_rms=float(np.sqrt(np.sum(V*div**2)/V.sum())),z=z.tolist(),pmean=pmean.tolist(),bulk=(Q/area.sum()).tolist(),rad=rad.tolist(),section_uz=uz[mid].tolist(),history=hist)
    print(json.dumps({k:v for k,v in data.items() if not isinstance(v,list)}),flush=True); return data
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--nr',type=int,default=3);a.add_argument('--nz',type=int,default=40);a.add_argument('--L',type=float,default=10);a.add_argument('--Re',type=float,default=20);a.add_argument('--graddiv',type=float,default=1);a.add_argument('--supg',type=float,default=1);a.add_argument('--pspg',type=float,default=1);a.add_argument('--profile',choices=['plug','parabolic'],default='plug');a.add_argument('--output',default='pipe.json');c=a.parse_args();r=run(c.nr,c.nz,c.L,c.Re,c.graddiv,c.supg,c.pspg,c.profile);open(c.output,'w').write(json.dumps(r,indent=2))
