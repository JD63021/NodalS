#pragma once
#include <cmath>
#if defined(__CUDACC__)
#define OM_HD __host__ __device__ __forceinline__
#else
#define OM_HD inline
#endif
namespace nodals_mapped {
// Wall-normal harmonic interpolation, with arithmetic P1 traces on both rings.
// Freeze the nodal state W in the spatial weights for one Picard solve.
// gp is the ordinary physical (or reference) P1 gradient array.
// Test functions remain P1. The trial weights sum to one, and multiplying
// them by the frozen nodal values exactly reproduces the nonlinear field.
template<class T, class G> OM_HD void omega_basis(const double l[4],const G gp[][3],unsigned m,const T W[4],double floor,double blend,double p[4],double g[4][3]) {
 for(int a=0;a<4;++a){p[a]=l[a];for(int d=0;d<3;++d)g[a][d]=gp[a][d];}
 if(blend==0||!m||m==15)return;
 double mass[2]={},sum[2]={},mean[2]={},count[2]={},avg[2]={},dm[2][3]={},dv[2][3]={};
 double values[4];
 for(int a=0;a<4;++a){int b=(m>>a)&1;values[a]=::fmax((double)W[a],floor);mass[b]+=l[a];sum[b]+=l[a]*values[a];avg[b]+=values[a];count[b]+=1;for(int d=0;d<3;++d)dm[b][d]+=gp[a][d];}
 for(int b=0;b<2;++b){mean[b]=mass[b]>1.e-14?sum[b]/mass[b]:avg[b]/count[b];}
 // On a pure-ring face the missing group is irrelevant to the trace. Its
 // mean is used only for the one-sided normal derivative at the endpoint.
 for(int a=0;a<4;++a){int b=(m>>a)&1;if(mass[b]>1.e-14)for(int d=0;d<3;++d)dv[b][d]+=(values[a]-mean[b])*gp[a][d]/mass[b];}
 const double D=mass[0]*mean[1]+mass[1]*mean[0];
 double dD[3];for(int d=0;d<3;++d)dD[d]=dm[0][d]*mean[1]+mass[0]*dv[1][d]+dm[1][d]*mean[0]+mass[1]*dv[0][d];
 for(int a=0;a<4;++a){int b=1-((m>>a)&1);double f=mean[b]/D;double w=1.+blend*(f-1.);p[a]=l[a]*w;for(int d=0;d<3;++d)g[a][d]=w*gp[a][d]+l[a]*blend*(dv[b][d]-f*dD[d])/D;}
}
}
#undef OM_HD
