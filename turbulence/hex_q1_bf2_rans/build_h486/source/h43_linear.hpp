#pragma once
// Componentwise SIMPLEC with a positive diagonal floor. Original A.d remains GS diagonal.
KERNEL void simplec43(int n,View a,const double*diag,const int*comp,double floorRatio,int enabled,double*d){IDX {double s=0;for(int j=a.r[i];j<a.r[i+1];j++)if(comp[a.c[j]]==comp[i])s+=a.v[j];d[i]=enabled?fmax(s,floorRatio*diag[i]):diag[i];}}
KERNEL void direction43(int n,double*p,const double*z,double beta){IDX {p[i]=z[i]+beta*p[i];}}
struct Linear43 {
 Persistent&P;Buf<int>comp;Buf<double>d,b,r,z,q,dp,ap;double floorRatio,ur,utol,ptol,patol;int umax,pmax;bool simplec;int nU=0,nP=0;
 static std::vector<int> components(Solver&s){std::vector<int>v(s.nv);for(int c=0;c<3;c++)for(int i=0;i<s.N;i++)if(s.ids[c*s.N+i]>=0)v[s.ids[c*s.N+i]]=c;return v;}
 Linear43(Persistent&p,double floor_,bool sc,double a,double u,double pr,double pa,int um,int pm):P(p),comp(components(p.s)),d(p.u.n),b(p.p.n),r(p.p.n),z(p.p.n),q(p.p.n),dp(p.p.n),ap(p.p.n),floorRatio(floor_),ur(a),utol(u),ptol(pr),patol(pa),umax(um),pmax(pm),simplec(sc){}
 void refresh(){RUN(simplec43,d.n,P.A.view(),P.A.d.p,comp.p,floorRatio,int(simplec),d.p);multiply(P.S,P.B,P.B,&d,&P.C);P.refresh();}
 double momentumResidual(){P.tmp.copy(P.ru);mv(P.A,P.u,P.tmp,-1,1);return norm(P.tmp,P.sum);}
 bool step(){P.ru.copy(P.f);mv(P.G,P.p,P.ru,-1,1);double u0=momentumResidual(),un=u0;int ui=0;double target=fmax(1e-12,utol*u0);while(un>target&&ui<umax){sweep(P.A,P.color,P.ru,P.u,false,P.o.damping);sweep(P.A,P.color,P.ru,P.u,true,P.o.damping);ui++;un=momentumResidual();if(!std::isfinite(un)||un>1e8*fmax(u0,1e-12))throw std::runtime_error("momentum MCGS diverged");}nU+=ui;
 b.copy(P.g);mv(P.D,P.u,b,1,-1);mv(P.C,P.p,b,-1,1);dp.zero();r.copy(b);q.zero();double p0=norm(r,P.sum),pn=p0,rzold=0;int pi=0;double targetp=fmax(patol,ptol*p0);while(pn>targetp&&pi<pmax){P.mg->rhs.copy(r);P.mg->cycle();z.copy(P.mg->x);double rz=inner3(r,z,P.sum);if(!(rz>0)||!std::isfinite(rz))throw std::runtime_error("PCG nonpositive preconditioner");RUN(direction43,q.n,q.p,z.p,pi?rz/rzold:0.);mv(P.S,q,ap);double qa=inner3(q,ap,P.sum);if(!(qa>0)||!std::isfinite(qa))throw std::runtime_error("PCG nonpositive curvature");double a=rz/qa;RUN(axpy23_k,dp.n,dp.p,q.p,a);r.copy(b);mv(P.S,dp,r,-1,1);pn=norm(r,P.sum);rzold=rz;pi++;}if(!std::isfinite(pn))throw std::runtime_error("PCG nonfinite");nP+=pi;mv(P.G,dp,P.tmp);RUN(corr23_k,P.u.n,P.u.p,P.tmp.p,d.p,ur);RUN(axpy23_k,P.p.n,P.p.p,dp.p,ur);
 std::cout<<"H43_LINEAR uPairs="<<ui<<" uDrop="<<un/fmax(u0,1e-30)<<" uAbs="<<un<<" uMet="<<(un<=target)<<" pIts="<<pi<<" pDrop="<<pn/fmax(p0,1e-30)<<" pAbs="<<pn<<" pMet="<<(pn<=targetp)<<std::endl;return un<=target&&pn<=targetp;
 }
};
