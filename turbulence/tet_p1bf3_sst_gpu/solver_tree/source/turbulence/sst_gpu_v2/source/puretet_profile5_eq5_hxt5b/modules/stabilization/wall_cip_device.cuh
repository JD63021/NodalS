#pragma once
#include "wall_cip_host.hpp"
namespace nodals_wall_cip {
using Real=hxt4b::Real;
__global__ void assemble(const Face*faces,const int*slot,int count,double strength,double metricCap,
 const Real*u0,const Real*u1,const Real*u2,Real*ax,Real*ay,Real*az,double*stats,bool audit){
 int i=blockIdx.x,j=threadIdx.x;if(i>=count)return;const Face&f=faces[i];
 __shared__ double scale,ratio;
 if(j==0){double v[3]={};const Real* u[3]={u0,u1,u2};for(int a=0;a<3;++a){for(int k=0;k<3;++k)v[a]+=(double)u[a][f.trace[k]]/3.;v[a]+=(double)u[a][f.trace[3]];}ratio=metric_multiplier(f.metric,v,metricCap);scale=strength*sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])*ratio;}
 __syncthreads();
 if(j<nd*nd){const int z=slot[(size_t)i*nd*nd+j];Real val=(Real)(scale*f.gram[j]);atomicAdd(ax+z,val);atomicAdd(ay+z,val);atomicAdd(az+z,val);}
 if(audit&&j==0){double e=0,absE=0;const Real* u[3]={u0,u1,u2};for(int a=0;a<nd;++a)for(int b=0;b<nd;++b){double v=0;for(int d=0;d<3;++d)v+=(double)u[d][f.g[a]]*(double)u[d][f.g[b]];double z=scale*f.gram[a*nd+b]*v;e+=z;absE+=fabs(z);}atomicAdd(stats,e);atomicAdd(stats+1,absE);atomicAdd(stats+3,ratio);if(metricCap>1.&&ratio>=metricCap)atomicAdd(stats+4,1.);if(!isfinite(e)||!isfinite(scale))atomicAdd(stats+2,1.);}
}
}
