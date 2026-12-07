#pragma once
// NodalS first-layer mapped axial P1 + unchanged BF3. Portable host/device core.
// Geometry, transverse velocities and SST scalar bases remain affine.
#include <cmath>
#if defined(__CUDACC__)
#define NMAP_HD __host__ __device__ __forceinline__
#else
#define NMAP_HD inline
#endif
namespace nodals_mapped {
NMAP_HD double spalding(double u){double x=.4*u;return u+::exp(-2.2)*(::expm1(x)-x-x*x/2-x*x*x/6);}
NMAP_HD double fp(double u){double x=.4*u;return 1+.4*::exp(-2.2)*(::expm1(x)-x-x*x/2);}
NMAP_HD double fpp(double u){double x=.4*u;return .16*::exp(-2.2)*(::expm1(x)-x);}
NMAP_HD double inverse(double y){if(y<=0)return 0;double lo=0,hi=y,u=::fmin(y,::log1p(y/::exp(-2.2))/.4);for(int k=0;k<64;++k){double r=spalding(u)-y;if(::fabs(r)<2e-14*(1+y))return u;if(r>0)hi=u;else lo=u;double v=u-r/fp(u);if(!(v>lo&&v<hi))v=lo+.5*(hi-lo);u=v;}return u;}
struct Config { double hp,theta,sh; int residualBF3; }; // NODALS_RESIDUAL_BF3_V1
NMAP_HD bool residual_face(unsigned inner,int a){return inner&&inner!=15&&a>=4&&a<8&&((15u^(1u<<(a-4)))&(~inner)&15u)!=0;}
NMAP_HD Config config(double hp,double theta){return {hp,theta,inverse(hp),0};}
// Component-dependent basis: c=0 mapped, c=1,2 ordinary. The derivative is
// with respect to affine reference coordinates, NOT to a mapped geometry.
NMAP_HD void basis(const double l[4],unsigned inner,Config m,int c,double p[8],double g[8][3]){
 const double gl[4][3]={{-1,-1,-1},{1,0,0},{0,1,0},{0,0,1}};
 for(int i=0;i<4;++i){p[i]=l[i];for(int d=0;d<3;++d)g[i][d]=gl[i][d];}
 for(int i=0;i<4;++i){int j[3],k=0;for(int a=0;a<4;++a)if(a!=i)j[k++]=a;p[4+i]=27*l[j[0]]*l[j[1]]*l[j[2]];for(int d=0;d<3;++d)g[4+i][d]=27*(gl[j[0]][d]*l[j[1]]*l[j[2]]+l[j[0]]*gl[j[1]][d]*l[j[2]]+l[j[0]]*l[j[1]]*gl[j[2]][d]);}
 if(c!=0||!inner||inner==15||m.theta==0||m.hp<=0||m.sh<=0)return;
 double t=0,gt[3]={};for(int i=0;i<4;++i)if(inner&(1u<<i)){t+=l[i];for(int d=0;d<3;++d)gt[d]+=gl[i][d];}
 double a,b,da,db;
 if(t<=1e-10){double ds=m.hp/m.sh;a=ds;da=0;b=1+(1-ds)*t;db=1-ds;}
 else if(1-t<=1e-8){double f=fp(m.sh),ds=m.hp/(m.sh*f),dds=-m.hp*m.hp*fpp(m.sh)/(m.sh*f*f*f),e=1-t;a=1+(1-ds)*e;da=ds-1;b=ds-.5*dds*e;db=.5*dds;}
 else{double z=inverse(m.hp*t),s=z/m.sh,ds=m.hp/(m.sh*fp(z));a=s/t;b=(1-s)/(1-t);da=(ds-a)/t;db=(b-ds)/(1-t);}
 if(m.residualBF3){
   // b=(1-s)/(1-t). B times b has the original physical wall trace,
   // vanishes at the inner interface and is continuous on mixed faces.
   const double q=1+m.theta*(b-1),dq=m.theta*db;
   for(int i=4;i<8;++i)if(residual_face(inner,i)){
     const double old=p[i];for(int d=0;d<3;++d)g[i][d]=q*g[i][d]+old*dq*gt[d];p[i]=old*q;
   }
   return;
 }
 for(int i=0;i<4;++i){bool in=inner&(1u<<i);double v=1+m.theta*((in?a:b)-1),dv=m.theta*(in?da:db);p[i]=l[i]*v;for(int d=0;d<3;++d)g[i][d]=v*gl[i][d]+l[i]*dv*gt[d];}
}
NMAP_HD void physical(const double g[8][3],const double invJ[9],double gp[8][3]){for(int a=0;a<8;++a)for(int d=0;d<3;++d)gp[a][d]=g[a][0]*invJ[d]+g[a][1]*invJ[3+d]+g[a][2]*invJ[6+d];}
// Reconstruct actual velocity and gradient, with BF3 weight applied ONLY for
// wall-law reconstruction. Use chi=1 for volume assembly/SST/legacy omega.
NMAP_HD void reconstruct(const double l[4],unsigned mask,Config m,const double I[9],const double U[3][8],double chi,double u[3],double gu[3][3]){
 for(int c=0;c<3;++c){double p[8],g[8][3],gp[8][3];basis(l,mask,m,c,p,g);physical(g,I,gp);u[c]=0;for(int d=0;d<3;++d)gu[c][d]=0;for(int a=0;a<8;++a){double v=U[c][a]*(a<4?1:chi);u[c]+=p[a]*v;for(int d=0;d<3;++d)gu[c][d]+=gp[a][d]*v;}}
}
// Keep the diagnostic and original mapped closure on the same cap.
NMAP_HD double robin_cap(double beta,double ut,double nu,double reportY){return ::fmin(beta,::fmax(ut,nu/reportY));}
// Robin target is independent of the implicit numerical conductance beta.
// In the weak equation, add beta*P_t u_new to LHS and add
// beta*P_t u_old - uTau^2 * direction to RHS. At a fixed point, the exact
// model traction is recovered for ANY positive bounded beta.
NMAP_HD void robin_target(double ut,double beta,const double n[3],const double wallOld[3],const double direction[3],double rhs[3],double target[3]){
 double wn=0,dn=0;for(int j=0;j<3;++j){wn+=wallOld[j]*n[j];dn+=direction[j]*n[j];}
 double d[3],mag=0;for(int j=0;j<3;++j){d[j]=direction[j]-dn*n[j];mag+=d[j]*d[j];}mag=::sqrt(mag);
 for(int j=0;j<3;++j){target[j]=mag>1e-30?ut*ut*d[j]/mag:0;rhs[j]=beta*(wallOld[j]-wn*n[j])-target[j];}
}
}
#undef NMAP_HD
