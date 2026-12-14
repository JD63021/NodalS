import numpy as np,itertools as it,json,time,argparse
from scipy.sparse import bmat
from scipy.sparse.linalg import bicgstab, LinearOperator
from simple import Simple
from numpy.polynomial.legendre import leggauss
from pipe import mesh
from mms import scatter

def run(nr=2,nz=8,L=10,Re=1e5,steps=60,gd=1.,supg=1.,pspg=1.,ur=.35,bf=True,mode="coupled",simple_tol=.01,outer_tol=.001,sweeps=4,omega=.9,alpha_p=.8,inner_cap=300,scalar_tol=.01):
 X,E,xy,area_tri,area,z=mesh(nr,nz,L); tri=area_tri; n=len(X); ns=len(xy); ne=len(E); nu=1/Re
 J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); neg=np.linalg.det(J)<0; E[neg,1:3]=E[neg,1:3][:,::-1]; J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1); V=np.linalg.det(J)/6; I=np.linalg.inv(J); g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),I); metric=np.einsum('eai,eaj->eij',I,I); g2=np.sum(I.sum(1)**2,axis=1); metric2=np.sum(metric**2,axis=(1,2)); gg=np.einsum('eia,eja->eij',g,g)
 U=np.concatenate([E+a*n for a in range(3)],axis=1); rad=np.linalg.norm(xy,axis=1); wall=np.tile(np.isclose(rad,.5),nz+1); inlet=X[:,2]==0; faces={}
 for e,ids in enumerate(E):
  for f in it.combinations(range(4),3):faces.setdefault(tuple(sorted(ids[list(f)])),[]).append((e,f))
 wf=[]
 for ix,own in faces.items():
  if len(own)!=1 or not wall[list(ix)].all():continue
  e,f=own[0]; pts=X[E[e,list(f)]]; cr=np.cross(pts[1]-pts[0],pts[2]-pts[0]); ar=np.linalg.norm(cr)/2; normal=cr/(2*ar); delta=pts.mean(0)-X[E[e]].mean(0)
  if normal@delta<0:normal=-normal
  wf.append((e,list(f),ar,normal,normal@delta))
 we=np.array([v[0] for v in wf]); wi=np.array([v[1] for v in wf]); wa=np.array([v[2] for v in wf]); wn=np.array([v[3] for v in wf]); wy=np.array([v[4] for v in wf]); wnodes=E[we[:,None],wi]; assert min(wy)>0
 coeff=np.zeros((len(wf),12)); eye=np.eye(3)
 for j in range(len(wf)):
  for a in range(3):coeff[j,4*a+wi[j]]=-(20/27)*wn[j,a]
 if not bf:coeff[:]=0
 def basis(N):
  b=np.broadcast_to(np.einsum('ac,i->aic',eye,N).reshape(12,3),(ne,12,3)).copy(); G=np.einsum('ac,eid->eaicd',eye,g).reshape(ne,12,3,3).copy(); lap=np.zeros((ne,12,3)); gdv=np.zeros_like(lap)
  if bf:
   nv=N[wi]; val=27*np.prod(nv,axis=1); grad=np.zeros((len(wf),3)); H=np.zeros((len(wf),3,3)); gf=g[we[:,None],wi]
   for j in range(3):
    l,m=(j+1)%3,(j+2)%3; grad+=27*(nv[:,l]*nv[:,m])[:,None]*gf[:,j]; H+=27*nv[:,j,None,None]*(gf[:,l,:,None]*gf[:,m,None,:]+gf[:,m,:,None]*gf[:,l,None,:])
   T=coeff[:,:,None]*wn[:,None,:]; np.add.at(b,we,T*val[:,None,None]); np.add.at(G,we,T[:,:,:,None]*grad[:,None,None,:]); np.add.at(lap,we,T*np.trace(H,axis1=1,axis2=2)[:,None,None]); np.add.at(gdv,we,np.einsum('fij,fkj->fki',H,T))
  div=np.trace(G,axis1=2,axis2=3); dp=div[:,:,None]*div[:,None,:]; vm=np.einsum('eicd,ejcd->eij',G,G+G.transpose(0,1,3,2))-2/3*dp
  return b,G,div,lap+gdv/3,dp,vm
 xx,ww=leggauss(3); xx=(xx+1)/2; ww=ww/2; Q=[]
 for i,j,k in it.product(range(3),repeat=3):
  a,b,c=xx[i],xx[j],xx[k]; N=np.array([(1-a)*(1-b)*(1-c),a,(1-a)*b,(1-a)*(1-b)*c]); w=6*ww[i]*ww[j]*ww[k]*(1-a)**2*(1-b); Q.append((N,w,basis(N)))
 Blocal=sum(-V[:,None,None]*w*N[None,:,None]*B[2][:,None,:] for N,w,B in Q); Bfull=scatter(Blocal,E,U,n,3*n); centroid=basis(np.full(4,.25)); P=eye[None]-wn[:,:,None]*wn[:,None,:]; fm=(np.ones((3,3))+np.eye(3))/12; Wids=np.concatenate([wnodes+a*n for a in range(3)],axis=1); wallmat=np.einsum('f,ab,fij->fiajb',wa,fm,P).reshape(len(wf),9,9)
 flux=lambda v:float(np.sum(area*v[tri].mean(1))); iv=np.maximum(1-2*rad,.035)**(1/7); iv*=area.sum()/flux(iv); bc=np.zeros(4*n); bc[2*n:2*n+ns]=iv; free=np.r_[np.concatenate([np.where(~inlet)[0]+a*n for a in range(3)]),3*n+np.arange(n)]; x=bc.copy(); x[2*n:3*n]=np.tile(iv,nz+1)
 ki=.00375; taui=.09**.25*.07/np.sqrt(ki); k=np.full(n,ki); tau=np.full(n,taui); freek=np.where(~inlet)[0]; fixedt=np.where(inlet|wall)[0]; freet=np.where(~(inlet|wall))[0]; massden=np.bincount(E.ravel(),weights=np.broadcast_to(V[:,None]/4,E.shape).ravel(),minlength=n)
 def wallstate(x,k):
  uc=np.einsum('eic,ei->ec',centroid[0],x[:3*n][U])[we]; ut=uc-np.sum(uc*wn,axis=1)[:,None]*wn; speed=np.linalg.norm(ut,axis=1); lo=np.zeros(len(wf)); hi=np.maximum(speed+np.sqrt(nu*speed/wy),1e-9)
  for _ in range(45):
   mid=(lo+hi)/2; up=speed/np.maximum(mid,1e-20); t=.4*up; sp=up+np.exp(-2.2)*(np.exp(np.minimum(t,700))-1-t-t*t/2-t*t*t/6); cond=sp>wy*mid/nu; lo=np.where(cond,mid,lo); hi=np.where(cond,hi,mid)
  fr=(lo+hi)/2; beta=np.where(speed>1e-10,fr**2/np.maximum(speed,1e-20),nu/wy); kval=k[E[we]].mean(1); lam=np.exp(-wy*np.sqrt(np.maximum(kval,1e-12))/nu/10); om=lam*6*nu/(.075*wy**2)+(1-lam)*fr/(.3*.4*wy); wv=np.broadcast_to(wa[:,None]/3,wnodes.shape); den=np.bincount(wnodes.ravel(),weights=wv.ravel(),minlength=n); num=np.bincount(wnodes.ravel(),weights=(wv*np.log(np.maximum(om,1e-8))[:,None]).ravel(),minlength=n); tb=tau.copy(); tb[wall]=np.exp(-num[wall]/den[wall]);tb[inlet]=taui
  return fr,beta,ut,tb
 def fields(N,B,x,k,tau):
  b,G,*_=B; u=np.einsum('eic,ei->ec',b,x[:3*n][U]); gu=np.einsum('eicd,ei->ecd',G,x[:3*n][U]); strain=gu+gu.transpose(0,2,1); S2=.5*np.sum(strain**2,axis=(1,2)); S=np.sqrt(S2); kval=np.maximum(k[E]@N,1e-12); tv=np.maximum(tau[E]@N,1e-8); om=1/tv; gk=np.einsum('ei,eid->ed',k[E],g); gt=np.einsum('ei,eid->ed',tau[E],g); gw=-om[:,None]**2*gt; dotkw=np.sum(gk*gw,axis=1); d=np.maximum(.5-np.linalg.norm(np.einsum('i,eid->ed',N,X[E])[:,:2],axis=1),1e-8); cd=np.maximum(2*.856*dotkw/om,1e-10); a11=np.sqrt(kval)/(.09*om*d); a12=500*nu/(d*d*om); a13=4*.856*kval/(cd*d*d); F1=np.tanh(np.minimum(np.minimum(np.maximum(a11,a12),a13),10)**4); F2=np.tanh(np.minimum(np.maximum(2*a11,a12),10)**2); sk=.85*F1+1-F1; sw=.5*F1+.856*(1-F1); beta=.075*F1+.0828*(1-F1); gamma=5/9*F1+.44*(1-F1); nt=.31*kval/np.maximum(.31*om,S*F2); pm=np.maximum(0,S2-2/3*np.trace(gu,axis1=1,axis2=2)**2); pk=np.minimum(nt*pm,.9*kval*om); op=gamma*np.where(nt>1e-12*nu,pk/np.maximum(nt,1e-20),pm); cross=2*.856*(1-F1)*dotkw/om; D=nu+sw*nt; reaction=2*D*np.sum(gw**2,axis=1)*tv**2+(op+np.maximum(cross,0))*tv; source=beta+np.maximum(-cross,0)*tv**2
  return u,nt,nu+sk*nt,.09*om,pk,D,reaction,source
 def flow(x,nut,fr,beta,ut):
  A=np.zeros((ne,12,12)); D=np.zeros((ne,4,12)); Gp=np.zeros((ne,12,4)); C=np.zeros((ne,4,4)); gn=np.einsum('ei,eid->ed',nut[E],g)
  for N,w,B in Q:
   b,G,div,vis2,dp,vm=B; wind=np.einsum('eic,ei->ec',b,x[:3*n][U]); visc=nu+nut[E]@N; adv=np.einsum('eicd,ed->eic',G,wind); strong=adv-visc[:,None,None]*vis2-np.einsum('ed,eicd->eic',gn,G+G.transpose(0,1,3,2))+(2/3)*gn[:,None,:]*div[:,:,None]; tm=1/np.sqrt(36*visc**2*metric2+np.einsum('ea,eab,eb->e',wind,metric,wind)); tc=1/(tm*g2); W=V*w
   A+=W[:,None,None]*(visc[:,None,None]*vm+gd*tc[:,None,None]*dp+np.einsum('eic,ejc->eij',b,adv)+supg*tm[:,None,None]*np.einsum('eic,ejc->eij',adv,strong)); Bp=-N[None,:,None]*div[:,None,:]; D+=W[:,None,None]*(Bp-pspg*tm[:,None,None]*np.einsum('eic,ejc->eij',g,strong)); Gp+=W[:,None,None]*(Bp.transpose(0,2,1)+supg*tm[:,None,None]*np.einsum('eic,ejc->eij',adv,g)); C+=W[:,None,None]*pspg*tm[:,None,None]*gg
  AA=scatter(A,U,U,3*n,3*n)+scatter(beta[:,None,None]*wallmat,Wids,Wids,3*n,3*n); H=bmat([[AA,scatter(Gp,U,E,3*n,n)],[scatter(D,E,U,n,3*n),-scatter(C,E,E,n,n)]],format='csr'); wr=-beta[:,None]*ut; load=(wa[:,None,None]/3*wr[:,:,None]*np.ones((1,1,3))).reshape(-1,9)+np.einsum('fij,fj->fi',beta[:,None,None]*wallmat,x[:3*n][Wids]); rhs=np.r_[np.bincount(Wids.ravel(),weights=load.ravel(),minlength=3*n),np.zeros(n)]; return H,rhs
 scalar_stats=[]
 def scalar(x,k,tau,mode,bcv,free):
  A=np.zeros((ne,4,4)); rhs=np.zeros((ne,4))
  for N,w,B in Q:
   u,nt,dk,rk,sk,dt,rt,st=fields(N,B,x,k,tau); D,r,s=(dk,rk,sk) if mode=='k' else (dt,rt,st); adv=np.einsum('ed,eid->ei',u,g); tm=1/np.sqrt(36*D**2*metric2+np.einsum('ea,eab,eb->e',u,metric,u)+r*r); test=N[None,:]+tm[:,None]*adv; W=V*w; A+=W[:,None,None]*(D[:,None,None]*gg+test[:,:,None]*(adv[:,None,:]+r[:,None,None]*N[None,None,:])); rhs+=W[:,None]*test*s[:,None]
  H=scatter(A,E,E,n,n); f=np.bincount(E.ravel(),weights=rhs.ravel(),minlength=n); y=bcv.copy(); M=H[free][:,free].tocsr(); old=(k if mode=='k' else tau)[free]; r=(f-H@bcv)[free]-M@old; cnt=[0]
  def cb(_):cnt[0]+=1
  if np.linalg.norm(r)>1e-25:
   pre=LinearOperator(M.shape,matvec=lambda v:v/M.diagonal()); d,info=bicgstab(M,r,M=pre,rtol=scalar_tol,atol=0,maxiter=150,callback=cb); rel=np.linalg.norm(M@d-r)/np.linalg.norm(r)
  else:d=np.zeros_like(r);info=0;rel=0.
  scalar_stats.append([mode,cnt[0],int(info),float(rel)]); y[free]=old+d; return y
 def viscosity(x,k,tau):
  num=np.zeros((ne,4))
  for N,w,B in Q:num+=(V*w)[:,None]*N[None,:]*fields(N,B,x,k,tau)[1][:,None]
  return np.bincount(E.ravel(),weights=num.ravel(),minlength=n)/massden
 def diagnostics(x,fr,beta,ut):
  p=x[3*n:].reshape(-1,ns); u=x[2*n:3*n].reshape(-1,ns); pm=np.array([flux(v)/area.sum() for v in p]); bulk=np.array([flux(v)/area.sum() for v in u]); mask=(z>=.4*L)&(z<=.8*L); slope=-np.polyfit(z[mask],pm[mask],1)[0]; drag=np.sum(wa*beta*ut[:,2]); fwall=8*drag/wa.sum(); normval=np.einsum('fja,fa->fj',x[:3*n].reshape(3,n).T[wnodes],wn); alpha=np.einsum('fi,fi->f',coeff,x[:3*n][U][we]); mean=normval.mean(1)+.45*alpha; dv=0.; absflux=0.; peak=0.
  for N,w,B in Q:dv+=np.sum(V*w*np.einsum('ei,ei->e',B[2],x[:3*n][U])**2)
  for Nf in [[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]]:
   vn=normval@Nf+27*np.prod(Nf)*alpha; absflux+=np.sum(wa*abs(vn))/3;peak=max(peak,np.max(abs(vn)))
  return dict(slope=float(slope),dp=float(pm[0]-pm[-1]),f_pressure=float(2*slope),f_wall=float(fwall),bulk_min=float(bulk.min()),bulk_max=float(bulk.max()),outlet_bulk=float(bulk[-1]),yp=float(np.average(fr*wy/nu,weights=wa)),max_face_mean=float(np.max(abs(mean))),wall_abs_flux_3point=float(absflux),wall_peak_3point=float(peak),div_rms=float(np.sqrt(dv/V.sum())),pmean=pm.tolist(),bulk=bulk.tolist())
 history=[]; inner_history=[]; start=time.perf_counter(); nut=viscosity(x,k,tau); nv=len(free)-n; solver=Simple(Bfull[:,free[:nv]],mode,sweeps,omega,alpha_p); base_scales=None; total_inner=0; total_pcg=0; pressure_misses=0; inner_misses=0; converged=False
 for step in range(1,steps+1):
  fr,beta,ut,tb=wallstate(x,k); tau[fixedt]=tb[fixedt]; H,f=flow(x,nut,fr,beta,ut); y=bc.copy(); Lsys=H[free][:,free].tocsr(); rhs=(f-H@bc)[free]; solver.update(Lsys,nv); v=x[free].copy(); r=rhs-Lsys@v; local_scales=[max(np.linalg.norm(r[:nv]),1e-14),max(np.linalg.norm(r[nv:]),1e-14)];
  if base_scales is None:base_scales=local_scales
  scales=base_scales; start_rm=np.linalg.norm(r[:nv])/scales[0]; start_rc=np.linalg.norm(r[nv:])/scales[1]; pm=[]; pc=[]; pi_tot=0
  for j in range(1,inner_cap+1):
   u,p,mrel,pr,pi,info=solver.step(v[:nv],v[nv:],rhs[:nv],rhs[nv:]); v=np.r_[u,p]; r=rhs-Lsys@v; rm=np.linalg.norm(r[:nv])/scales[0]; rc=np.linalg.norm(r[nv:])/scales[1]; pm.append(mrel);pc.append(pr);pi_tot+=pi;pressure_misses+=int(info!=0)
   if not np.isfinite(max(rm,rc)) or max(rm,rc)>1e8:break
   if max(rm,rc)<simple_tol and j>=2:break
  total_inner+=j; total_pcg+=pi_tot; inner_misses+=int(max(rm,rc)>=simple_tol); inner_history.append(dict(outer=step,simple=j,mom=float(rm),cont=float(rc),pcg=pi_tot,pred_mean=float(np.mean(pm)),pressure_mean=float(np.mean(pc)),start_mom=float(start_rm),start_cont=float(start_rc),local_mom=float(np.linalg.norm(r[:nv])/local_scales[0]),local_cont=float(np.linalg.norm(r[nv:])/local_scales[1])))
  if not np.all(np.isfinite(v)) or max(rm,rc)>1e8: raise RuntimeError(f"SIMPLE diverged step={step} j={j} mom={rm} cont={rc}")
  y[free]=v; change=np.linalg.norm(y-x)/max(np.linalg.norm(y),1e-30); x+=ur*(y-x)
  kb=np.zeros(n); kb[inlet]=ki; ky=scalar(x,k,tau,'k',kb,freek); negk=int(np.sum(ky<1e-12)); ky=np.maximum(ky,1e-12); kc=np.linalg.norm(ky-k)/np.linalg.norm(k); k+=ur*(ky-k)
  tb0=np.zeros(n); tb0[fixedt]=tb[fixedt]; ty=scalar(x,k,tau,'tau',tb0,freet); negt=int(np.sum(ty<1e-8)); ty=np.clip(ty,np.maximum(1e-8,tau/2),np.minimum(1e4,tau*2)); ty[fixedt]=tb[fixedt]; tc=np.linalg.norm(ty-tau)/np.linalg.norm(tau); tau+=ur*(ty-tau); nut+=ur*(viscosity(x,k,tau)-nut)
  if step==1 or step%10==0 or step==steps or max(change,kc,tc)<outer_tol:
   fr,beta,ut,tb=wallstate(x,k); d=diagnostics(x,fr,beta,ut); row=dict(it=step,simple_iterations=j,simple_mom=float(rm),simple_cont=float(rc),pcg=pi_tot,flow_change=float(change),k_change=float(kc),tau_change=float(tc),negative_k=negk,negative_tau=negt,k_min=float(k.min()),k_max=float(k.max()),tau_min=float(tau.min()),tau_max=float(tau.max()),nut_max=float(nut.max()),**d); history.append(row); print(json.dumps({a:b for a,b in row.items() if not isinstance(b,list)}),flush=True)
  if max(change,kc,tc,start_rm,start_rc)<outer_tol and step>=20:converged=True;break
 fr,beta,ut,tb=wallstate(x,k); H,f=flow(x,nut,fr,beta,ut); rr=(H@x-f)[free]; final_rm=np.linalg.norm(rr[:nv])/base_scales[0]; final_rc=np.linalg.norm(rr[nv:])/base_scales[1]; res=np.linalg.norm(rr)/max(np.linalg.norm((f-H@bc)[free]),1e-30); d=diagnostics(x,fr,beta,ut); fm=.02
 for _ in range(50):fm=1/(-2*np.log10(2.51/(Re*np.sqrt(fm))))**2
 return dict(mode=mode,converged=converged,final_mom_rtol=float(final_rm),final_cont_rtol=float(final_rc),simple_tol=simple_tol,outer_tol=outer_tol,sweeps=sweeps,omega=omega,alpha_p=alpha_p,scalar_tol=scalar_tol,total_simple=total_inner,total_pcg=total_pcg,pressure_misses=pressure_misses,inner_misses=inner_misses,amg_levels=[a.shape[0] for a in solver.amg.A],scalar_stats=scalar_stats,inner_history=inner_history,tets=ne,nodes=n,dofs=4*n,wall_faces=len(wf),wall_cells=len(set(we)),Re=Re,L=L,nu=nu,graddiv=gd,supg=supg,pspg=pspg,bf3=bf,steps=step,seconds=time.perf_counter()-start,flow_residual=float(res),changes=[float(change),float(kc),float(tc)],moody=float(fm),history=history,**d)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--nr',type=int,default=2);a.add_argument('--nz',type=int,default=8);a.add_argument('--L',type=float,default=10);a.add_argument('--Re',type=float,default=1e5);a.add_argument('--steps',type=int,default=60);a.add_argument('--gd',type=float,default=1);a.add_argument('--supg',type=float,default=1);a.add_argument('--pspg',type=float,default=1);a.add_argument('--ur',type=float,default=.35);a.add_argument('--no-bf',action='store_true');a.add_argument('--output',default='result.json');a.add_argument('--mode',choices=['coupled','segregated'],default='coupled');a.add_argument('--simple-tol',type=float,default=.01);a.add_argument('--outer-tol',type=float,default=.001);a.add_argument('--sweeps',type=int,default=4);a.add_argument('--omega',type=float,default=.9);a.add_argument('--alpha-p',type=float,default=.8);a.add_argument('--inner-cap',type=int,default=300);a.add_argument('--scalar-tol',type=float,default=.01);c=a.parse_args();r=run(c.nr,c.nz,c.L,c.Re,c.steps,c.gd,c.supg,c.pspg,c.ur,not c.no_bf,c.mode,c.simple_tol,c.outer_tol,c.sweeps,c.omega,c.alpha_p,c.inner_cap,c.scalar_tol);open(c.output,'w').write(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if not isinstance(v,list)}))
