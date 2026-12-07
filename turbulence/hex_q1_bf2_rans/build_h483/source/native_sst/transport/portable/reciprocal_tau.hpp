#pragma once
#include <cmath>
#ifdef __CUDACC__
#define TAU_HD __host__ __device__ __forceinline__
#else
#define TAU_HD inline
#endif
namespace nodals { namespace tau {
template<class R> TAU_HD void reconstruct(const R* W,const double* l,const double (*g)[3],R floor,R& om,R* gw){
 R t=0,gt[3]={};
 for(int i=0;i<4;++i){const R v=R(1)/(W[i]>floor?W[i]:floor); t+=R(l[i])*v;for(int d=0;d<3;++d)gt[d]+=R(g[i][d])*v;}
 om=R(1)/t;for(int d=0;d<3;++d)gw[d]=-om*om*gt[d];
}
template<class R> struct Coeff {R reaction,source;};
template<class R> TAU_HD Coeff<R> coefficients(R D,R om,const R* gw,R beta,R prod,R cross){
 const R tau=R(1)/om;const R norm=(gw[0]*gw[0]+gw[1]*gw[1]+gw[2]*gw[2])*tau*tau;
 return {R(2)*D*norm+(prod+(cross>R(0)?cross:R(0)))*tau,beta+(cross<R(0)?-cross*tau*tau:R(0))};
}
// Local T5C trust interval in tau, intersected with a fixed physical box.
// Caller validates finite inputs, 0 < tmin <= tmax, factor >= 1.
struct BoundedUpdate { double value; int absoluteLower,absoluteUpper,stepLower,stepUpper; };
TAU_HD double clamp_value(double t,double lo,double hi){return t<lo?lo:(t>hi?hi:t);}
TAU_HD BoundedUpdate bounded_update(double candidate,double old,double tmin,double tmax,double factor){
 const double center=clamp_value(old,tmin,tmax);
 const double lo=center/factor>tmin?center/factor:tmin;
 const double hi=center>tmax/factor?tmax:center*factor;
 return {clamp_value(candidate,lo,hi),int(candidate<tmin),int(candidate>tmax),
         int(candidate<lo && lo>tmin),int(candidate>hi && hi<tmax)};
}
}}
#undef TAU_HD
