#pragma once
#include "mapped_p1.hpp"
#if defined(__CUDACC__)
#define NN_HD __host__ __device__ __forceinline__
#else
#define NN_HD inline
#endif
namespace nodals_mapped {
// Shape uses the same frozen nominal h+ as the velocity mapping, not Moody
// for the amplitude. Project to the inner vertex group at fixed barycentric ratios.
NN_HD double inner_fraction(const double l[4],unsigned mask){double t=0;for(int i=0;i<4;++i)if(mask&(1u<<i))t+=l[i];return ::fmax(0.,::fmin(1.,t));}
NN_HD void inner_projection(const double l[4],unsigned mask,double t,double li[4]){for(int i=0;i<4;++i)li[i]=(mask&(1u<<i))&&t>0?l[i]/t:0.;}
NN_HD double nut_shape(double t,Config c){if(t<=0)return 0;if(t>=1)return 1;return ::fmax(0.,::fmin(1.,(fp(inverse(c.hp*t))-1)/(fp(c.sh)-1)));}
// Recover S(h+t) from the already tabulated mapped P1 weights, avoiding
// another inverse evaluation at every quadrature point.
NN_HD double nut_shape_from_basis(double t,unsigned mask,Config c,const double p[8]){
 if(t<=0)return 0;if(t>=1)return 1;
 if(c.theta<1e-6)return nut_shape(t,c);
 double s=0;for(int i=0;i<4;++i)if(mask&(1u<<i))s+=p[i];
 const double u=c.sh*::fmax(0.,::fmin(1.,(s-(1-c.theta)*t)/c.theta));
 return ::fmax(0.,::fmin(1.,(fp(u)-1)/(fp(c.sh)-1)));
}
// Keep the SST destruction, cross diffusion and blending unchanged. Apply
// exactly the existing SST production cap and small-nut omega limit.
template<class R,class State> NN_HD void reconstruct_nut(State& q,R nut,R metric,R k,R om,R nu,R betaStar){
 q.nut=::fmax(R(0),nut);
 q.pk=::fmin(q.nut*metric,R(10)*betaStar*k*om);
 const R tiny=::fmax(R(1e-12)*nu,R(1e-20));
 q.omegaProductionAudit=q.gamma*(q.nut>tiny?q.pk/q.nut:metric);
 q.srcOmega=q.omegaProductionAudit+q.omegaCrossAudit;
}
}
#undef NN_HD
