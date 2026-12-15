// Standalone CPU geometry/ray sampler for NodalS-lite. No changes to volume FEM.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <omp.h>
#include "centroid_guard.hpp"
struct V{double a[3];};
static V add(V a,V b){for(int j=0;j<3;++j)a.a[j]+=b.a[j];return a;}
static V mul(V a,double s){for(double& x:a.a)x*=s;return a;}
static double dot(V a,V b){return a.a[0]*b.a[0]+a.a[1]*b.a[1]+a.a[2]*b.a[2];}
static double norm(V a){return std::sqrt(dot(a,a));}
static V tangent(V a,V n){return add(a,mul(n,-dot(a,n)));}
static double spy(double u){double x=.4*u;return u+std::exp(-2.2)*(std::expm1(std::min(x,700.))-x-x*x/2-x*x*x/6);}
static double root(double U,double y,double nu){if(U<=1e-14)return 0.;double lo=0,hi=std::max(U+std::sqrt(nu*U/y),1e-9);for(int i=0;i<45;++i){double m=(lo+hi)/2;if(spy(U/std::max(m,1e-20))>y*m/nu)lo=m;else hi=m;}return (lo+hi)/2;}
struct Mesh{const V* X;const int* E;const V* g;const V* normals;const int* adj;const int* mask;const V* U;const double* k;double nu;};
static void bary(const Mesh&m,int e,V p,double*b){V d=add(p,mul(m.X[m.E[4*e]],-1));b[0]=1.;for(int j=1;j<4;++j){b[j]=dot(m.g[4*e+j],d);b[0]-=b[j];}}
static V velocity(const Mesh&m,int e,const double*b,bool bf){V u{};for(int j=0;j<4;++j)u=add(u,mul(m.U[m.E[4*e+j]],b[j]));if(bf)for(int f=0;f<4;++f)if(m.mask[e]&(1<<f)){double z=27.,s=0.;V n=m.normals[4*e+f];for(int j=0;j<4;++j)if(j!=f){z*=b[j];s+=dot(m.U[m.E[4*e+j]],n);}u=add(u,mul(n,-20./27*s*z));}return u;}
static double kval(const Mesh&m,int e,const double*b){double k=0;for(int j=0;j<4;++j)k+=b[j]*m.k[m.E[4*e+j]];return std::max(k,1e-12);}
// Walk only face-adjacent tetrahedra. Reject ambiguous edge/vertex exits and exterior crossings.
static bool sample(const Mesh&m,int owner,V o,V n,double y,int& e,double*b){e=owner;double t=0;V d=mul(n,-1.);for(int it=0;it<4096;++it){V p=add(o,mul(d,t));bary(m,e,p,b);for(int j=0;j<4;++j)if(b[j]<-2e-7||b[j]>1+2e-7)return false;double dt=std::numeric_limits<double>::infinity();int f=-1;bool tie=false;for(int j=0;j<4;++j){double r=dot(m.g[4*e+j],d);if(r>=-1e-12)continue;double z=std::max(0.,b[j])/(-r);if(z<dt-1e-12){dt=z;f=j;tie=false;}else if(std::abs(z-dt)<=1e-12)tie=true;}if(y-t<=dt-1e-11||f<0){bary(m,e,add(o,mul(d,y)),b);for(int j=0;j<4;++j)if(b[j]<-1e-8||b[j]>1+1e-8)return false;return true;}if(tie||dt<=1e-12)return false;int next=m.adj[4*e+f];if(next<0)return false;t+=dt;e=next;}return false;}
// Absolute-y+ least squares (older ray-integral B objective). Bracket by point roots.
static double fit(const double*speed,const double*y,const double*w,int n,double nu){double lo=1e300,hi=0;for(int j=0;j<n;++j){double r=root(speed[j],y[j],nu);lo=std::min(lo,r);hi=std::max(hi,r);}if(hi<=1e-14)return 0;if(hi-lo<=1e-12*hi)return hi;lo=std::max(lo,hi*1e-8);auto J=[&](double u){double s=0;for(int j=0;j<n;++j){double r=spy(speed[j]/u)-y[j]*u/nu;s+=w[j]*r*r;}return s;};double a=std::log(lo),b=std::log(hi),p=.6180339887498948482,x=b-p*(b-a),z=a+p*(b-a),f=J(std::exp(x)),g=J(std::exp(z));for(int i=0;i<48;++i){if(f<=g){b=z;z=x;g=f;x=b-p*(b-a);f=J(std::exp(x));}else{a=x;x=z;f=g;z=a+p*(b-a);g=J(std::exp(z));}}return std::exp(f<=g?x:z);}
static double omega(double y,double fr,double k,double nu){double lam=std::exp(-y*std::sqrt(std::max(k,1e-12))/nu/10);return lam*6*nu/(.075*y*y)+(1-lam)*fr/(.3*.4*y);}
// Cache only ray traversal, barycentric coordinates and the reference friction.
static bool cached_sample(const Mesh&m,int owner,V o,V n,double y,int& e,double*b,int* ce,double* cb,int slot){
 int &q=ce[slot];double* a=cb+4*slot;
 if(q==-2){int p;double z[4];if(sample(m,owner,o,n,y,p,z)){q=p;std::copy(z,z+4,a);}else q=-1;}
 if(q<0)return false;e=q;std::copy(a,a+4,b);return true;
}
extern "C" int a7_adaptive_sample_guarded(int nf,const V*X,const int*E,const V*g,const V*normals,const int*adj,const int*mask,const int*owner,const int*opp,const int*physical,const V*U,const double*k,double nu,const double*lag,double low,double high,double tau_target,double maxdist,int threads,double*out,double*diag,int refresh,double* ref,int*cache_e,double*cache_b,int guard_momentum,int guard_tau){
 Mesh m{X,E,g,normals,adj,mask,U,k,nu};int bad=0;
 #pragma omp parallel for num_threads(threads) schedule(dynamic,64) reduction(+:bad)
 for(int f=0;f<nf;++f){double*s=out+8*f,*d=diag+9*f;std::fill(s,s+8,0.);std::fill(d,d+9,0.);if(!physical[f])continue;int e=owner[f],op=opp[f];V n=normals[4*e+op],o{};for(int j=0;j<4;++j)if(j!=op)o=add(o,mul(X[E[4*e+j]],1./3));double h=-dot(n,add(X[E[4*e+op]],mul(o,-1)))/4;double cb[4]={.25,.25,.25,.25};V cu=tangent(velocity(m,e,cb,true),n);double cs=norm(cu),cf=root(cs,h,nu),ck=kval(m,e,cb);int*ce=cache_e+30LL*f;double*cbcache=cache_b+120LL*f;
 if(refresh){ref[f]=lag[f]>1e-8?lag[f]:cf;std::fill(ce,ce+30,-2);}
 double uref=ref[f];
 V v=cu;double fr=cf,yl=h,yh=h;int mode=0;double sy[12],sp[12],w[12];
 // Composite two-point Gauss on six equal panels (12 evaluations). P1 for momentum ray fit.
 if(uref>1e-8){double yl0=low*nu/uref;double targets[3]={high,std::min(150.,high),low};for(int attempt=0;attempt<3;++attempt){double hi=targets[attempt]*nu/uref;if(nodals_below_centroid(guard_momentum,hi,h)){mode=4;continue;}if(hi>maxdist||hi<=0)continue;int ec;double bc[4];if(!cached_sample(m,e,o,n,hi,ec,bc,ce,cbcache,attempt*13))continue;if(attempt==2||hi<=yl0*(1+1e-12)){V a=tangent(velocity(m,ec,bc,false),n);double speed=norm(a);if(speed<=1e-14)continue;v=a;fr=root(speed,hi,nu);yl=yh=hi;mode=3;break;}V mean{};bool ok=true;for(int j=0;j<12;++j){int panel=j/2;double pos=(panel+.5+(j%2?1.:-1.)/(2*std::sqrt(3.)))/6.;sy[j]=yl0+(hi-yl0)*pos;int ec2;double b[4];if(!cached_sample(m,e,o,n,sy[j],ec2,b,ce,cbcache,attempt*13+1+j)){ok=false;break;}V a=tangent(velocity(m,ec2,b,false),n);sp[j]=norm(a);w[j]=1./12;mean=add(mean,mul(a,w[j]));}if(!ok||norm(mean)<=1e-12)continue;fr=fit(sp,sy,w,12,nu);if(!std::isfinite(fr))continue;v=mean;yl=yl0;yh=hi;mode=attempt+1;break;}}
 // Independent BF3 point for reciprocal omega. Same blended closure as lite at selected height.
 double yt=h,ft=cf,kt=ck;int tm=0;if(uref>1e-8){double targets[3]={tau_target,std::min(150.,tau_target),low};for(int j=0;j<3;++j){double y=targets[j]*nu/uref;int ec;double b[4];if(nodals_below_centroid(guard_tau,y,h)){tm=4;continue;}if(y<=0||y>maxdist||!cached_sample(m,e,o,n,y,ec,b,ce,cbcache,27+j))continue;double speed=norm(tangent(velocity(m,ec,b,true),n));yt=y;ft=root(speed,y,nu);kt=kval(m,ec,b);tm=j+1;break;}}
 double speed=norm(v),beta=speed>1e-10?fr*fr/speed:nu/yh;if(!(beta>0))beta=nu/yh;double om=std::max(omega(yt,ft,kt,nu),1e-8);for(int j=0;j<3;++j)s[j]=v.a[j];s[3]=speed;s[4]=fr;s[5]=beta;s[6]=yh*fr/nu;s[7]=om;
 d[0]=mode;d[1]=tm;d[2]=yl;d[3]=yh;d[4]=yt;d[5]=yl*fr/nu;d[6]=yh*fr/nu;d[7]=yt*ft/nu;d[8]=h*cf/nu;if(!(h>0&&om>0&&beta>0))++bad;for(int j=0;j<8;++j)if(!std::isfinite(s[j]))++bad;
 }return bad;
}

// Legacy ABI remains available for baseline parity audits.
extern "C" int a7_adaptive_sample(int nf,const V*X,const int*E,const V*g,const V*normals,const int*adj,const int*mask,const int*owner,const int*opp,const int*physical,const V*U,const double*k,double nu,const double*lag,double low,double high,double tau_target,double maxdist,int threads,double*out,double*diag,int refresh,double* ref,int*cache_e,double*cache_b){
 return a7_adaptive_sample_guarded(nf,X,E,g,normals,adj,mask,owner,opp,physical,U,k,nu,lag,low,high,tau_target,maxdist,threads,out,diag,refresh,ref,cache_e,cache_b,0,0);
}
