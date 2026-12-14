// Assembly library owns these buffers; SIMPLE borrows them for one call.
struct Handoff {
 Buf<double> a,d,g,c,di,iv,f,h;
 int device=-1;
 Handoff(int nv,int np):a(0),d(0),g(0),c(0),di(nv),iv(6*nv),f(nv),h(np){
#ifdef __CUDACC__
 ::ck(cudaGetDevice(&device));
#endif
 }
 smp::DeviceFlow view(){return {a.p,d.p,g.p,c.p,di.p,iv.p,f.p,h.p,device,f.n,h.n,a.n,d.n,g.n,c.n};}
};
static std::unique_ptr<Handoff> pending;
RK void gather_blocks(int n,const int*ids,const double*src,double*dst){RLOOP(n)for(int j=0;j<9;++j)dst[9*i+j]=src[9*ids[i]+j];}
RK void gather_vec(int n,const int*ids,const double*src,double*dst){RLOOP(n)dst[i]=src[ids[i]];}
RK void gather_diag(int n,const int*ids,smp::View<double>A,double*dst,int*bad){RLOOP(n){int r=ids[i];double v=0;for(int k=A.r[r];k<A.r[r+1];++k)if(A.c[k]==r)v=A.v[k];dst[i]=v;if(!(v>0&&std::isfinite(v)))tet::fail(bad);}}
RK void rhs_bc(int n,const int*ids,const double*src,double*dst){RLOOP(n)dst[i]=(src?src[ids[i]]:0)-dst[i];}
inline void handoff_flow(smp::Mat<double>&A,smp::Mat<double>&D,smp::Mat<double>&G,smp::Mat<double>&C,Buf<double>&U,Buf<double>&F,Buf<double>&nb,int nf,const int*free,const int*map,const double*bc,const g4b::HostReduction*red,const double*p,double*norms,double*stats,bool audit){
 if(pending||nf<=0||nf%3||nf>A.n||nf>INT_MAX/6||!red||!p)throw std::runtime_error("G4C2 invalid or outstanding handoff");
 std::fill_n(stats,7,0.);auto t=smp::Clock::now();Buf<int> ids(nf,free),fm(A.m,map),bad(1);Buf<double> bv(A.m,bc);int np=C.n;
 for(int k=0;k<3;++k){int nr=k==1?D.n:nf;int z=k==0?A.v.n:(k==1?D.v.n:G.v.n);if(red[k].nr!=nr||red[k].rp[0]!=0||red[k].rp[nr]<0||red[k].rp[nr]>z)throw std::runtime_error("G4C2 invalid reduced graph");}
 {Buf<double> P(np,p),rr(A.n),rf(nf),rc(np),sum(1);RR(smp::assign<double>,A.n,rr.p,F.p);RR(smp::mv<double>,A.n,A.view(),U.p,rr.p,-1.,1.);RR(smp::mv<double>,A.n,G.view(),P.p,rr.p,-1.,1.);RR(gather_vec,nf,ids.p,rr.p,rf.p);RR(smp::mv<double>,np,D.view(),U.p,rc.p,1.,0.);RR(smp::mv<double>,np,C.view(),P.p,rc.p,-1.,1.);norms[0]=smp::norm(nf,rf.p,sum);norms[1]=smp::norm(np,rc.p,sum);if(!std::isfinite(norms[0]+norms[1]))throw std::runtime_error("G4C2 nonfinite frozen residual");}
 auto h=std::make_unique<Handoff>(nf,np);sync();stats[0]=smp::elapsed(t);
 t=smp::Clock::now();RR(gather_diag,nf,ids.p,A.view(),h->di.p,bad.p);RR(gather_blocks,nf/3,ids.p,nb.p,h->iv.p);sync();h->c=std::move(C.v);C.r.release();C.c.release();nb.release();U.release();stats[2]+=smp::elapsed(t);
#ifdef __CUDACC__
 stats[4]=4.*(nf+double(A.m))+8.*(A.m+double(np));stats[5]=16.;
#endif
 auto one=[&](smp::Mat<double>&M,const g4b::HostReduction&r,Buf<double>&dst,Buf<double>*act,bool rows,bool cols){auto tt=smp::Clock::now();Buf<int> rp(r.nr+1,r.rp);dst=Buf<double>(r.rp[r.nr]);sync();stats[1]+=smp::elapsed(tt);tt=smp::Clock::now();g4b::launch_reduce(r.nr,M.view(),rows?ids.p:nullptr,cols?fm.p:nullptr,rp.p,dst.p,act?bv.p:nullptr,act?act->p:nullptr,bad.p);sync();stats[2]+=smp::elapsed(tt);
#ifdef __CUDACC__
 stats[4]+=4.*rp.n;
#endif
 if(audit){tt=smp::Clock::now();dst.get(r.out);if(act)act->get(r.action);stats[3]+=smp::elapsed(tt);
#ifdef __CUDACC__
 stats[5]+=8.*(dst.n+(act?act->n:0));
#endif
 }M.v.release();M.r.release();M.c.release();};
 one(A,red[0],h->a,&h->f,true,true);one(D,red[1],h->d,&h->h,false,true);one(G,red[2],h->g,nullptr,true,false);
 t=smp::Clock::now();RR(rhs_bc,nf,ids.p,F.p,h->f.p);RR(rhs_bc,np,(const int*)nullptr,(const double*)nullptr,h->h.p);int fail;bad.get(&fail);if(fail)throw std::runtime_error("G4C2 invalid diagonal or reduced graph");sync();stats[2]+=smp::elapsed(t);
#ifdef __CUDACC__
 stats[5]+=4.;
#endif
 pending=std::move(h);stats[6]=double(smp::peak_bytes);
}
