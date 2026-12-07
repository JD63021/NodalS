#pragma once
#include "mapped_omega.hpp"
#if defined(__CUDACC__)
#define OMP_HD __host__ __device__ __forceinline__
#else
#define OMP_HD inline
#endif
namespace nodals_mapped {
// Frozen trial state: use the identical omega basis as the volume operator.
// Ordinary P1 test functions are retained, even for the point constraint.
template<class T> OMP_HD void omega_point_state(const double l[4],const double gp[][3],unsigned m,const T W[4],double floor,double blend,double p[4],double& value,double grad[3]) {
 double g[4][3];omega_basis(l,gp,m,W,floor,blend,p,g);
 value=0.;for(int d=0;d<3;++d)grad[d]=0.;
 for(int a=0;a<4;++a){double w=::fmax((double)W[a],floor);value+=p[a]*w;for(int d=0;d<3;++d)grad[d]+=g[a][d]*w;}
}
OMP_HD double omega_point_matrix(double coeff,double test,double trial){return coeff*test*trial;}
OMP_HD double omega_point_rhs(double coeff,double test,double target){return coeff*test*target;}
}
#undef OMP_HD
