#pragma once
#include "spalding_core.hpp"
#if defined(__CUDACC__)
#define RAY_HD __host__ __device__ __forceinline__
#else
#define RAY_HD inline
#endif
namespace nodals { namespace wall { namespace rayfit {
// One quadrature node, in a strictly contained tetrahedral ray segment.
struct Node { int face,cell; double l[4],y,w; };
struct Data { double speed,root; };
RAY_HD bool accum(const Node* a,const Data* d,int n,double nu,double ut,double& J,double& g,double& h){
  if(!(ut>0 && nu>0 && n>0)||!isfinite(ut))return false;
  J=g=h=0;
  for(int i=0;i<n;++i){
    double up=d[i].speed/ut, r=spy(up,.4,5.5)-a[i].y*ut/nu;
    double dr=-(up/ut)*spyd_newton(up,.4,5.5)-a[i].y/nu;
    J+=a[i].w*r*r;g+=a[i].w*r*dr;h+=a[i].w*dr*dr;
  }
  return isfinite(J)&&isfinite(g)&&isfinite(h)&&h>0;
}
RAY_HD double objective(const Node* a,const Data* d,int n,double nu,double ut){
  if(!(ut>0 && nu>0))return 1.e300;
  double J=0;
  for(int i=0;i<n;++i){double r=spy(d[i].speed/ut,.4,5.5)-a[i].y*ut/nu;J+=a[i].w*r*r;}
  return isfinite(J)?J:1.e300;
}
// Same absolute-y+ objective and safeguarded GN as the discrete fit.
// The root range brackets every minimizer: all residuals decrease strictly
// with uTau, so below every root J decreases, above every root J increases.
// Use the original broad positive bracket and a tighter golden fallback.
RAY_HD bool fit(const Node* a,const Data* d,int n,double nu,double& ut,double& J){
  double sum=0,sw=0,rlo=1.e300,rhi=0,umax=0;
  for(int i=0;i<n;++i){
    if(!(a[i].w>0&&a[i].y>0&&d[i].root>=0&&d[i].speed>=0)||
       !isfinite(d[i].root)||!isfinite(d[i].speed))return false;
    sum+=a[i].w*d[i].root;sw+=a[i].w;
    rlo=fmin(rlo,d[i].root);rhi=fmax(rhi,d[i].root);umax=fmax(umax,d[i].speed);
  }
  if(!(sw>0&&nu>0))return false;
  if(umax<=1.e-14){ut=J=0;return true;}
  double scale=sum/sw;if(!(scale>0&&isfinite(scale)))return false;
  double lo=fmax(1.e-10,.05*scale),hi=fmax(20.*scale,100.*lo);
  if(rlo>0)lo=fmax(1.e-10,fmin(lo,.2*rlo));hi=fmax(hi,5.*rhi);
  ut=fmin(hi,fmax(lo,scale));
  bool done=false;
  for(int k=0;k<16;++k){
    double g,h,J0;
    if(!accum(a,d,n,nu,ut,J0,g,h))break;
    double step=g/h, trial=fmin(hi,fmax(lo,ut-step));
    double jt=objective(a,d,n,nu,trial);
    for(int ls=0;ls<12 && jt>J0;++ls){step*=.5;trial=fmin(hi,fmax(lo,ut-step));jt=objective(a,d,n,nu,trial);}
    if(jt>J0||jt>=1.e299)break;
    double rel=fabs(trial-ut)/fmax(ut,1.e-30);ut=trial;
    if(rel<1.e-10){done=true;break;}
  }
  if(!done){
    double l=log(lo),r=log(hi);const double p=.6180339887498948482;
    double x1=r-p*(r-l),x2=l+p*(r-l),f1=objective(a,d,n,nu,exp(x1)),f2=objective(a,d,n,nu,exp(x2));
    for(int k=0;k<56;++k){
      if(f1<=f2){r=x2;x2=x1;f2=f1;x1=r-p*(r-l);f1=objective(a,d,n,nu,exp(x1));}
      else{l=x1;x1=x2;f1=f2;x2=l+p*(r-l);f2=objective(a,d,n,nu,exp(x2));}
    }
    ut=exp(f1<=f2?x1:x2);
  }
  J=objective(a,d,n,nu,ut);
  return ut>0&&isfinite(ut)&&J<1.e299;
}
}}}
#undef RAY_HD
