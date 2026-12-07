#pragma once
#include <cmath>
#ifdef __CUDACC__
#define WCIP_HD __host__ __device__
#else
#define WCIP_HD
#endif
namespace nodals_wall_cip {
// Each row is the physical gradient of a barycentric basis function.
// Evaluate the inverse directional metric by sum of squares rather than
// forming an ill-conditioned quadratic tensor on thin tetrahedra.
struct DirectionMetric { double grad[2][4][3], nf[3], nw[3], h2, orientation; };
WCIP_HD inline double dot3(const double*a,const double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
WCIP_HD inline double directional_h2(const DirectionMetric&m,const double*d){
 double h[2];
 for(int i=0;i<2;++i){double g=0.;for(int k=0;k<4;++k){double x=dot3(m.grad[i][k],d);g+=x*x;}h[i]=sqrt((4./3.)/g);}
 double x=2.*h[0]*h[1]/(h[0]+h[1]);return x*x;
}
// Legacy is a strict opt-out. Metric mode augments only; near stagnation
// fall back to the original wall-tangential penalty. Cap is on coefficient,
// not length. The direction and speed are lagged for each assembly.
WCIP_HD inline double metric_multiplier(const DirectionMetric&m,const double*v,double cap){
 if(cap<=1. || m.orientation<=1.e-14)return 1.;
 double n=dot3(v,m.nw),t[3];for(int i=0;i<3;++i)t[i]=v[i]-n*m.nw[i];
 double v2=dot3(v,v),t2=dot3(t,t);if(!(t2>1.e-12*v2) || !(t2>0.))return 1.;
 double inv=1./sqrt(t2);for(int i=0;i<3;++i)t[i]*=inv;
 double b[3]={m.nw[1]*t[2]-m.nw[2]*t[1],m.nw[2]*t[0]-m.nw[0]*t[2],m.nw[0]*t[1]-m.nw[1]*t[0]};
 double a=dot3(m.nf,t),c=dot3(m.nf,b);
 double r=(directional_h2(m,t)*a*a+directional_h2(m,b)*c*c)/(m.h2*m.orientation);
 return fmin(cap,fmax(1.,r));
}
}
#undef WCIP_HD
