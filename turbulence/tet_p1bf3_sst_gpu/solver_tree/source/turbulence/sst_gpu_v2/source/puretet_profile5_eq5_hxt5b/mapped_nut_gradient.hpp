#pragma once
#include "mapped_nut_core.hpp"
#if defined(__CUDACC__)
#define NB_HD __host__ __device__ __forceinline__
#else
#define NB_HD inline
#endif
namespace nodals_mapped {
// The velocity mapping is frozen in nominal h+; the SST interface amplitude
// remains solution-dependent. This is an effective scalar closure for the
// idealized 1D mapped axial shear, not a 3D tensor stress identity.
NB_HD double mapped_gradient(double u,Config c){return (1.-c.theta)+c.theta*c.hp/(c.sh*fp(u));}
NB_HD double mapped_gradient_ratio(double t,Config c){
 t=::fmax(0.,::fmin(1.,t));return mapped_gradient(c.sh,c)/mapped_gradient(inverse(c.hp*t),c);
}
NB_HD double mapped_gradient_ratio_from_basis(double t,unsigned mask,Config c,const double p[8]){
 if(t<=0)return mapped_gradient(c.sh,c)/mapped_gradient(0.,c);
 if(t>=1)return 1.;
 if(c.theta<1e-6)return mapped_gradient_ratio(t,c);
 double s=0;for(int i=0;i<4;++i)if(mask&(1u<<i))s+=p[i];
 double u=c.sh*::fmax(0.,::fmin(1.,(s-(1.-c.theta)*t)/c.theta));
 return mapped_gradient(c.sh,c)/mapped_gradient(u,c);
}
NB_HD double gradient_consistent_nut(double ratio,double anchor,double nu){return ::fmax(0.,(nu+::fmax(0.,anchor))*ratio-nu);}
// At t=0 the projected inner ratios are undefined. Use the inner-group
// barycentre for that measure-zero trace only; volume uses the original rays.
NB_HD void gradient_inner_projection(const double l[4],unsigned mask,double t,double li[4]){
 if(t>1e-14){inner_projection(l,mask,t,li);return;}
 int n=0;for(int i=0;i<4;++i)if(mask&(1u<<i))++n;
 for(int i=0;i<4;++i)li[i]=(mask&(1u<<i))?1./n:0.;
}
}
#undef NB_HD
