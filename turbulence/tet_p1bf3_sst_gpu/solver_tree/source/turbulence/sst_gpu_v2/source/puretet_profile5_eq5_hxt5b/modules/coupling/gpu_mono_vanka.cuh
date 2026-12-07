#pragma once
// Experimental NodalS GPU monolithic NSE: exact frozen M3 9-block momentum CSR
// coupled to the production B_N/B_N^T P0 divergence. k and omega unchanged.
// Outer: device-resident right FGMRES. PC: one-ring pressure-cell additive Vanka,
// exact local A(24) LU + local scalar pressure Schur. No AMG in the monolithic solve.
// Requires the stage22d4i BF3 reduced wall space and F1B cached wall tensor.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <cstdint>
#include <type_traits>
#include <cfloat>
#include <stdexcept>
#include <string>
#include <vector>

namespace nodals_gpu_mono {
using Real=hxt4b::Real;
constexpr int V=24;
constexpr int FV=25;
// Patch solvers: 0=block LU(A24)+pressure Schur, 1=full LU(25),
// 2=unpreconditioned fixed-iteration GMRES(25) on local coupled patch.

constexpr int TPB=128;

// All arrays are component-major globally: [ux (nv),uy (nv),uz (nv),p (np)].
__global__ void pack_old(int nv,int np,const Real*u0,const Real*u1,const Real*u2,
                         const Real*p,Real*x){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<nv){x[i]=u0[i];x[nv+i]=u1[i];x[2*(std::size_t)nv+i]=u2[i];}
  if(i<np)x[3*(std::size_t)nv+i]=p[i];
}
__global__ void unpack_new(int nv,int np,const Real*x,Real*u0,Real*u1,Real*u2,
                           Real*p,int pin){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<nv){u0[i]=x[i];u1[i]=x[nv+i];u2[i]=x[2*(std::size_t)nv+i];}
  if(i<np)p[i]=(i==pin)?Real(0):x[3*(std::size_t)nv+i];
}
__global__ void rhs_velocity(int nv,const Real*reducedMomentum,
    const Real*bt0,const Real*bt1,const Real*bt2,Real*b){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<nv){b[i]=reducedMomentum[i]-bt0[i];
    b[nv+i]=reducedMomentum[nv+i]-bt1[i];
    b[2*(std::size_t)nv+i]=reducedMomentum[2*(std::size_t)nv+i]-bt2[i];}
}
__global__ void rhs_pressure(int nv,int np,int pin,const Real*src,Real*b){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<np)b[3*(std::size_t)nv+i]=(i==pin)?Real(0):-src[i];
}
__global__ void sub_bt(int nv,Real*y,const Real*bt0,const Real*bt1,const Real*bt2){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<nv){y[i]-=bt0[i];y[nv+i]-=bt1[i];y[2*(std::size_t)nv+i]-=bt2[i];}
}
__global__ void pin_equation(int nv,int pin,const Real*x,Real*y){
  if(blockIdx.x==0&&threadIdx.x==0&&pin>=0)y[3*(std::size_t)nv+pin]=x[3*(std::size_t)nv+pin];
}
__global__ void pressure_pin(int nv,int pin,Real*x){
  if(blockIdx.x==0&&threadIdx.x==0&&pin>=0)x[3*(std::size_t)nv+pin]=Real(0);
}
__global__ void residual(int n,const Real*b,const Real*ax,Real*r){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)r[i]=b[i]-ax[i];
}
__global__ void cover_init(int ntet,const nodals_hxt1::TetVel*tv,int*cover){
  const int c=blockIdx.x*blockDim.x+threadIdx.x;
  if(c>=ntet)return;
  for(int a=0;a<8;++a)atomicAdd(cover+tv[c].g[a],1);
}
__global__ void weighted_velocity(int nv,int np,int pin,const int*cover,
    Real*delta,Real*accum,double omega){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<nv){const int n=cover[i];
    if(n>0)for(int d=0;d<3;++d){const std::size_t g=(std::size_t)d*nv+i;
      accum[g]+=(Real)(omega*delta[g]/n);}}
  if(i<np && i!=pin){const std::size_t g=3*(std::size_t)nv+i;
    accum[g]+=(Real)(omega*delta[g]);}
}
template<class PatchReal>
__device__ inline void lu_solve(const PatchReal*lu,const unsigned char*swap,Real*r){
  for(int k=0;k<V;++k){const int q=swap[k];const Real t=r[k];r[k]=r[q];r[q]=t;}
  for(int i=0;i<V;++i)for(int j=0;j<i;++j)r[i]-=lu[i*V+j]*r[j];
  for(int i=V-1;i>=0;--i){for(int j=i+1;j<V;++j)r[i]-=lu[i*V+j]*r[j];r[i]/=lu[i*V+i];}
}
// One thread per tetra: factor the 24x24 A block in global (not thread-local)
// memory to avoid >600 registers per thread. Pivoting is partial, all FP64.
template<class PatchReal>
__global__ void build_patches(int ntet,int nv,int pin,std::size_t nnz,
    const nodals_hxt1::TetVel*tv,
    const std::int64_t*arow,const std::int32_t*acol,const Real*k,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const int*faceByBubble,const hxt5b::TetFacePlan*faces,
    PatchReal*lu,unsigned char*sw,Real*ainvb,Real*schur,unsigned long long*bad){
  const int c=blockIdx.x*blockDim.x+threadIdx.x;
  if(c>=ntet)return;
  const auto cell=tv[c];
  PatchReal*L=lu+(std::size_t)c*V*V;
  unsigned char*P=sw+(std::size_t)c*V;
  Real*Q=ainvb+(std::size_t)c*V;
  Real b[V]{};
  // Verify that all active divergence coefficients live in the local tet star.
  for(auto z=brow[c];z<brow[c+1];++z){
    const int col=bcol[z];bool found=false;
    for(int a=0;a<8;++a)if(cell.g[a]==col){found=true;
      b[3*a+0]=bx[z];b[3*a+1]=by[z];b[3*a+2]=bz[z];break;}
    if(!found && (bx[z]!=Real(0)||by[z]!=Real(0)||bz[z]!=Real(0))){
      atomicAdd(bad,1ULL);return;}
  }
  for(int a=0;a<8;++a){
    const int row=cell.g[a];
    for(auto z=arow[row];z<arow[row+1];++z){
      const int col=acol[z];
      for(int t=0;t<8;++t)if(col==cell.g[t]){
        for(int d=0;d<3;++d)for(int e=0;e<3;++e)
          {
            const Real val=k[((std::size_t)d*3+e)*nnz+z];
            if(!isfinite((double)val) ||
                (sizeof(PatchReal)==4 && fabs((double)val)>(double)FLT_MAX)){
              atomicAdd(bad,1ULL);return;
            }
            L[(3*a+d)*V+(3*t+e)]=(PatchReal)val;
          }
      }
    }
  }
  // BF3 wall-normal null-space completion, exactly like M3's local block.
  for(int a=0;a<8;++a){
    const int fi=faceByBubble[cell.g[a]];
    if(fi>=0){
      const auto face=faces[fi];
      double scale=1.e-20;
      for(int d=0;d<3;++d)scale=fmax(scale,fabs((double)L[(3*a+d)*V+3*a+d]));
      for(int d=0;d<3;++d)for(int e=0;e<3;++e)
        L[(3*a+d)*V+3*a+e]+=(Real)(scale*face.n[d]*face.n[e]);
    }
  }
  // Exact fixed-space block elimination, including both RHS and B columns.
  for(int a=0;a<8;++a)for(int d=0;d<3;++d){
    const int j=3*a+d;const int ent=cell.g[a];
    if((d==2?maskZ[ent]:maskXY[ent])!=0){
      for(int t=0;t<V;++t){L[j*V+t]=Real(0);L[t*V+j]=Real(0);}
      L[j*V+j]=Real(1);b[j]=Real(0);
    }
  }
  for(int i=0;i<V;++i)Q[i]=b[i];
  for(int t=0;t<V;++t){
    int p=t;double vmax=fabs((double)L[t*V+t]);
    for(int i=t+1;i<V;++i){const double v=fabs((double)L[i*V+t]);
      if(v>vmax){vmax=v;p=i;}}
    if(!isfinite(vmax)||!(vmax>1.e-28)){atomicAdd(bad,1ULL);return;}
    P[t]=(unsigned char)p;
    if(p!=t)for(int j=0;j<V;++j){const PatchReal tmp=L[t*V+j];L[t*V+j]=L[p*V+j];L[p*V+j]=tmp;}
    for(int i=t+1;i<V;++i){L[i*V+t]/=L[t*V+t];const PatchReal fac=L[i*V+t];
      for(int j=t+1;j<V;++j)L[i*V+j]-=fac*L[t*V+j];}
  }
  lu_solve(L,P,Q);
  double s=0.0;
  for(int a=0;a<V;++a)s+=(double)b[a]*(double)Q[a];
  if((c!=pin)&&(!isfinite(s)||fabs(s)<1.e-28)){atomicAdd(bad,1ULL);return;}
  schur[c]=(c==pin)?Real(1):(Real)s;
}

// Alternative local Vanka operator [A24 -b; b^T 0]. The matrix is saved as
// 25x25 on-device and optionally factored with partial pivoting. One thread
// per tetrahedron; all patches use the frozen global M3/B coefficients.
// This is exactly the same local saddle-point matrix as block Schur Vanka;
// pin pressure locally at c==pin to remove the global gauge.
template<class PatchReal>
__global__ void build_patches_coupled(int ntet,int nv,int pin,std::size_t nnz,
    const nodals_hxt1::TetVel*tv,
    const std::int64_t*arow,const std::int32_t*acol,const Real*k,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const int*faceByBubble,const hxt5b::TetFacePlan*faces,
    PatchReal*mat,unsigned char*sw,bool doLU,unsigned long long*bad){
  const int c=blockIdx.x*blockDim.x+threadIdx.x;
  if(c>=ntet)return;
  const auto cell=tv[c];
  PatchReal*L=mat+(std::size_t)c*FV*FV;
  unsigned char*P=doLU?(sw+(std::size_t)c*FV):nullptr;
  Real b[V]{};
  for(auto z=brow[c];z<brow[c+1];++z){
    const int col=bcol[z];bool found=false;
    for(int a=0;a<8;++a)if(cell.g[a]==col){found=true;
      b[3*a+0]=bx[z];b[3*a+1]=by[z];b[3*a+2]=bz[z];break;}
    if(!found && (bx[z]!=Real(0)||by[z]!=Real(0)||bz[z]!=Real(0))){
      atomicAdd(bad,1ULL);return;}
  }
  // M3 CSR: component-major nine-block coupling, same as block Vanka.
  for(int a=0;a<8;++a){
    const int row=cell.g[a];
    for(auto z=arow[row];z<arow[row+1];++z){
      const int col=acol[z];
      for(int t=0;t<8;++t)if(col==cell.g[t]){
        for(int d=0;d<3;++d)for(int e=0;e<3;++e)
          {
            const Real val=k[((std::size_t)d*3+e)*nnz+z];
            if(!isfinite((double)val)||
                (sizeof(PatchReal)==4 && fabs((double)val)>(double)FLT_MAX)){
              atomicAdd(bad,1ULL);return;
            }
            L[(3*a+d)*FV+(3*t+e)]=(PatchReal)val;
          }
      }
    }
  }
  // Mirror the original BF3 null-space completion.
  for(int a=0;a<8;++a){
    const int fi=faceByBubble[cell.g[a]];
    if(fi>=0){
      const auto face=faces[fi];
      double scale=1.e-20;
      for(int d=0;d<3;++d)scale=fmax(scale,fabs((double)L[(3*a+d)*FV+3*a+d]));
      for(int d=0;d<3;++d)for(int e=0;e<3;++e)
        L[(3*a+d)*FV+3*a+e]+=(Real)(scale*face.n[d]*face.n[e]);
    }
  }
  for(int a=0;a<8;++a)for(int d=0;d<3;++d){
    const int j=3*a+d;const int ent=cell.g[a];
    if((d==2?maskZ[ent]:maskXY[ent])!=0){
      for(int t=0;t<V;++t){L[j*FV+t]=Real(0);L[t*FV+j]=Real(0);}
      L[j*FV+j]=Real(1);b[j]=Real(0);
    }
  }
  if(c!=pin){
    for(int j=0;j<V;++j){if(sizeof(PatchReal)==4 && fabs((double)b[j])>(double)FLT_MAX){
      atomicAdd(bad,1ULL);return;}
      L[j*FV+V]=(PatchReal)-b[j];L[V*FV+j]=(PatchReal)b[j];}
  }else L[V*FV+V]=Real(1);
  if(!doLU)return;  // GMRES mode uses the assembled, unfactored patch.
  for(int t=0;t<FV;++t){
    int pivot=t;double vmax=fabs((double)L[t*FV+t]);
    for(int i=t+1;i<FV;++i){const double v=fabs((double)L[i*FV+t]);
      if(v>vmax){vmax=v;pivot=i;}}
    if(!isfinite(vmax)||!(vmax>1.e-28)){atomicAdd(bad,1ULL);return;}
    P[t]=(unsigned char)pivot;
    if(pivot!=t)for(int j=0;j<FV;++j){const PatchReal tmp=L[t*FV+j];
      L[t*FV+j]=L[pivot*FV+j];L[pivot*FV+j]=tmp;}
    for(int i=t+1;i<FV;++i){L[i*FV+t]/=L[t*FV+t];const PatchReal fac=L[i*FV+t];
      for(int j=t+1;j<FV;++j)L[i*FV+j]-=fac*L[t*FV+j];}
  }
}
template<class PatchReal>
__device__ inline void full_lu_solve(const PatchReal*lu,const unsigned char*piv,Real*r){
  for(int k=0;k<FV;++k){const int q=piv[k];const Real t=r[k];r[k]=r[q];r[q]=t;}
  for(int i=0;i<FV;++i)for(int j=0;j<i;++j)r[i]-=lu[i*FV+j]*r[j];
  for(int i=FV-1;i>=0;--i){for(int j=i+1;j<FV;++j)r[i]-=lu[i*FV+j]*r[j];
    r[i]/=lu[i*FV+i];}
}
// NODALS_VANKA_INEXACT_CONTINUE_20261115
// Fixed-budget unpreconditioned local GMRES, with restarted Krylov windows.
// Local dimension is 25, so restart is 2..25. The total iterations can be
// any positive int (e.g. 100/200): we recompute true LOCAL residual every
// restart rather than silently capping total work at 25. Early termination
// is permitted only for effectively exact local convergence/breakdown.
// All local Krylov storage stays O(25^2), independent of iteration budget.
template<class PatchReal>
__device__ inline bool local_gmres_fixed(const PatchReal*mat,const Real*rhs,
    int iterations,int localRestart,Real*out){
  Real basis[FV+1][FV]{};
  double hh[FV+1][FV]{}, cs[FV]{},sn[FV]{},g[FV+1]{};
  double initial=0.0;
  for(int i=0;i<FV;++i){out[i]=Real(0);initial+=(double)rhs[i]*(double)rhs[i];}
  initial=sqrt(initial);
  if(!isfinite(initial))return false;
  if(initial<1.e-30)return true;
  const int window=localRestart<FV?localRestart:FV;
  if(window<2 || iterations<1)return false;
  int executed=0;
  while(executed<iterations){
    // True residual of LOCAL operator on the current local solution.
    Real r[FV]{};
    double nr=0.0;
    for(int i=0;i<FV;++i){
      double ax=0.;for(int k=0;k<FV;++k)ax+=(double)mat[i*FV+k]*(double)out[k];
      const double v=(double)rhs[i]-ax;
      if(!isfinite(v))return false;
      r[i]=(Real)v;nr+=v*v;
    }
    nr=sqrt(nr);
    if(!isfinite(nr))return false;
    if(nr<=1.e-13*initial || nr<1.e-30)return true;
    for(int i=0;i<FV;++i)basis[0][i]=(Real)((double)r[i]/nr);
    g[0]=nr;
    int steps=0;
    const int remaining=iterations-executed;
    const int cycleLength=(remaining<window)?remaining:window;
    for(int j=0;j<cycleLength;++j){
      for(int i=0;i<=j+1;++i)hh[i][j]=0.;
      Real w[FV]{};
      for(int i=0;i<FV;++i){
        double sum=0.;for(int k=0;k<FV;++k)
          sum+=(double)mat[i*FV+k]*(double)basis[j][k];
        w[i]=(Real)sum;
      }
      for(int rep=0;rep<2;++rep)for(int i=0;i<=j;++i){
        double dot=0.;for(int k=0;k<FV;++k)dot+=(double)basis[i][k]*(double)w[k];
        hh[i][j]+=dot;
        for(int k=0;k<FV;++k)w[k]-=(Real)(dot*basis[i][k]);
      }
      double wn=0.;for(int i=0;i<FV;++i)wn+=(double)w[i]*(double)w[i];
      wn=sqrt(wn);
      if(!isfinite(wn))return false;
      hh[j+1][j]=wn;
      if(wn>1.e-30)for(int i=0;i<FV;++i)basis[j+1][i]=(Real)((double)w[i]/wn);
      for(int i=0;i<j;++i){const double a=hh[i][j],b=hh[i+1][j];
        hh[i][j]=cs[i]*a+sn[i]*b;hh[i+1][j]=-sn[i]*a+cs[i]*b;}
      const double aa=hh[j][j],bb=hh[j+1][j],rho=hypot(aa,bb);
      cs[j]=rho>0?aa/rho:1.;sn[j]=rho>0?bb/rho:0.;
      hh[j][j]=rho;hh[j+1][j]=0.;
      g[j+1]=-sn[j]*g[j];g[j]=cs[j]*g[j];
      ++executed;steps=j+1;
      if(wn<1.e-30 || fabs(g[j+1])<=1.e-13*nr)break;
    }
    if(!steps)break;
    double y[FV]{};
    for(int i=steps-1;i>=0;--i){double v=g[i];
      for(int j=i+1;j<steps;++j)v-=hh[i][j]*y[j];
      if(!isfinite(v)||fabs(hh[i][i])<1.e-30)return false;
      y[i]=v/hh[i][i];
    }
    for(int j=0;j<steps;++j)for(int i=0;i<FV;++i)
      out[i]+=(Real)(y[j]*basis[j][i]);
    for(int i=0;i<FV;++i)if(!isfinite((double)out[i]))return false;
  }
  return true;
}
#include "gpu_mono_vanka_matrixfree.cuh"

template<class PatchReal>
__global__ void patch_apply_coupled(int ntet,int nv,int pin,
    const nodals_hxt1::TetVel*tv,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const PatchReal*mat,const unsigned char*piv,int mode,int localIts,int localRestart,
    const Real*r,Real*delta,unsigned long long*bad,const int*ids,double damping){
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=ntet)return;
  const int c=ids?ids[t]:t;
  const auto cell=tv[c];
  Real local[FV]{},z[FV]{};
  for(int a=0;a<8;++a)for(int d=0;d<3;++d){
    const int ent=cell.g[a];
    local[3*a+d]=(d==2?maskZ[ent]:maskXY[ent])?Real(0):r[(std::size_t)d*nv+ent];
  }
  local[V]=(c==pin)?Real(0):r[3*(std::size_t)nv+c];
  const PatchReal*L=mat+(std::size_t)c*FV*FV;
  if(mode==1){
    for(int i=0;i<FV;++i)z[i]=local[i];
    full_lu_solve(L,piv+(std::size_t)c*FV,z);
  }else{
    if(!local_gmres_fixed(L,local,localIts,localRestart,z)){
      atomicAdd(bad,1ULL);return;
    }
  }
  for(int i=0;i<FV;++i)if(!isfinite((double)z[i])){
    atomicAdd(bad,1ULL);return;
  }
  if(ids){
    for(int i=0;i<V;++i)if(!isfinite((double)z[i])){atomicAdd(bad,1ULL);return;}
    for(int a=0;a<8;++a)for(int d=0;d<3;++d)
      delta[(std::size_t)d*nv+cell.g[a]]+=(Real)(damping*(double)z[3*a+d]);
    if(c!=pin)delta[3*(std::size_t)nv+c]+=(Real)(damping*(double)z[V]);
  }else{
  for(int a=0;a<8;++a)for(int d=0;d<3;++d)
    atomicAdd(delta+(std::size_t)d*nv+cell.g[a],z[3*a+d]);
  if(c!=pin)delta[3*(std::size_t)nv+c]=z[V];
  }
}
template<class PatchReal>
__global__ void patch_apply(int ntet,int nv,int pin,const nodals_hxt1::TetVel*tv,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    const PatchReal*lu,const unsigned char*sw,const Real*ainvb,const Real*schur,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*r,Real*delta,unsigned long long*bad,const int*ids,double damping){
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=ntet)return;
  const int c=ids?ids[t]:t;
  const auto cell=tv[c];
  Real z[V]{};Real b[V]{};
  for(int a=0;a<8;++a)for(int d=0;d<3;++d)
    z[3*a+d]=(d==2?maskZ[cell.g[a]]:maskXY[cell.g[a]])?Real(0):r[(std::size_t)d*nv+cell.g[a]];
  for(auto q=brow[c];q<brow[c+1];++q){
    const int col=bcol[q];
    for(int a=0;a<8;++a)if(cell.g[a]==col){b[3*a]=maskXY[col]?Real(0):bx[q];
      b[3*a+1]=maskXY[col]?Real(0):by[q];
      b[3*a+2]=maskZ[col]?Real(0):bz[q];break;}
  }
  // Match the fixed-space rows and B column masks in the factorization.
  const PatchReal*L=lu+(std::size_t)c*V*V;
  const unsigned char*P=sw+(std::size_t)c*V;
  lu_solve(L,P,z);
  Real p=Real(0);
  if(c!=pin){
    double btu=0.0;for(int i=0;i<V;++i)btu+=(double)b[i]*(double)z[i];
    p=(Real)(((double)r[3*(std::size_t)nv+c]-btu)/(double)schur[c]);
    if(!isfinite((double)p)){atomicAdd(bad,1ULL);return;}
    for(int i=0;i<V;++i)z[i]+=ainvb[(std::size_t)c*V+i]*p;
  }
  if(ids){
    for(int i=0;i<V;++i)if(!isfinite((double)z[i])){atomicAdd(bad,1ULL);return;}
    for(int a=0;a<8;++a)for(int d=0;d<3;++d)
      delta[(std::size_t)d*nv+cell.g[a]]+=(Real)(damping*(double)z[3*a+d]);
    if(c!=pin)delta[3*(std::size_t)nv+c]+=(Real)(damping*(double)p);
  }else{
  for(int a=0;a<8;++a)for(int d=0;d<3;++d)
    atomicAdd(delta+(std::size_t)d*nv+cell.g[a],z[3*a+d]);
  if(c!=pin)delta[3*(std::size_t)nv+c]=p;
  }
}
// EXP/VANKA-SCHUR-20261115: global pressure Schur stage after local Vanka.
// The MONOLITHIC operator remains [A -B^T; B 0], unchanged.  C is a diagonal
// inverse of the assembled nine-block M3 momentum matrix (with fixed rows
// removed).  S~ = B C B^T, and p = S~^{-1}(r_c - B C r_u); u=C(r_u+B^T p).
// One AMG V-cycle approximates S~^{-1}; outer FGMRES retains the exact K.
// NODALS_BF3_AXIS_NULL_V1: A constrained wall-BF3 *normal* coordinate may
// have A_cc=0 exactly because u_bubble is represented in the tangent plane.
// For strictly axis-aligned faces only, using inv(C_cc)=0 is the consistent
// coordinatewise pseudo-inverse. This is NOT a repair of the physical A.
// Validate: BF3 face ownership, axis normal, positive tangent diagonals,
// negligible entire eliminated M3 row, negligible pressure divergence coupling.
// Everything else (negative/NaN/missing DOF) remains a hard error.
__device__ inline double schur_bf3_coeff(int d,int e,std::size_t q,
    std::size_t nnz,const Real*k,const Real*ax,const Real*ay,const Real*az,
    const int*lookup,const Real*delta,std::size_t active,int structured){
  return structured?
    (double)hxt5d::m3_struct_fetch(d,e,q,ax,ay,az,lookup,delta,active):
    (double)k[((std::size_t)d*3+e)*nnz+q];
}
__device__ inline bool schur_verified_axis_null(
    int i,int c,int p1Count,int nv,int nfaces,std::size_t nnz,
    const std::int64_t*row,const std::int32_t*col,
    const Real*k,const Real*ax,const Real*ay,const Real*az,
    const int*lookup,const Real*delta,std::size_t active,int structured,
    const int*faceByBubble,const hxt5b::TetFacePlan*faces,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz){
  if(i<p1Count||i>=nv||!faceByBubble||!faces)return false;
  const int fi=faceByBubble[i];
  if(fi<0||fi>=nfaces)return false;
  const auto f=faces[fi];
  if(f.cell<0||!isfinite((double)f.area)||!(f.area>0))return false;
  double n2=0;
  for(int d=0;d<3;++d){
    if(!isfinite((double)f.n[d]))return false;
    n2+=(double)f.n[d]*(double)f.n[d];
  }
  const double nc=(double)f.n[c];
  if(fabs(n2-1.)>1.e-10 || 1.-nc*nc>1.e-12)return false;
  std::int64_t qdiag=-1;
  for(std::int64_t q=row[i];q<row[i+1];++q){
    if(col[q]==i){qdiag=q;break;}
  }
  if(qdiag<0)return false;
  // The other two velocity directions must have healthy positive stiffness.
  double scale=0.;
  for(int d=0;d<3;++d)if(d!=c){
    const double v=schur_bf3_coeff(d,d,(std::size_t)qdiag,nnz,k,
      ax,ay,az,lookup,delta,active,structured);
    if(!isfinite(v)||!(v>1.e-28))return false;
    scale=fmax(scale,v);
  }
  // Check the ENTIRE eliminated normal row, not only its diagonal block.
  // A large coupling here would disprove a legitimate null coordinate.
  for(std::int64_t q=row[i];q<row[i+1];++q)
    for(int e=0;e<3;++e){
      const double v=schur_bf3_coeff(c,e,(std::size_t)q,nnz,k,
        ax,ay,az,lookup,delta,active,structured);
      if(!isfinite(v)||fabs(v)>1.e-10*scale)return false;
    }
  // Pressure coupling of a wall BF3 normal coordinate must also vanish.
  // Scale against actual face area (B is volume-integrated divergence).
  const double bTol=1.e-9*(double)f.area;
  if(brow&&bcol&&bx&&by&&bz){
    for(auto q=brow[f.cell];q<brow[f.cell+1];++q)if(bcol[q]==i){
      if(!isfinite((double)bx[q])||!isfinite((double)by[q])||
         !isfinite((double)bz[q])||
         fabs((double)bx[q])>bTol||fabs((double)by[q])>bTol||
         fabs((double)bz[q])>bTol)return false;
    }
  }else return false;
  return true;
}
__global__ void schur_inverse_diagonal(int nv,std::size_t nnz,
    const std::int64_t*row,const std::int32_t*col,const Real*k,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*augDiag,Real*inv,unsigned long long*bad,
    int p1Count,int nfaces,const int*faceByBubble,
    const hxt5b::TetFacePlan*faces,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    int allowAxisNull,unsigned long long*nullAccepted){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=nv)return;
  std::int64_t d=-1;
  for(auto q=row[i];q<row[i+1];++q)if(col[q]==i){d=q;break;}
  if(d<0){atomicAdd(bad,1ULL);return;}
  for(int c=0;c<3;++c){
    const bool fixed=(c==2?maskZ[i]:maskXY[i])!=0;
    if(fixed){inv[(std::size_t)c*nv+i]=Real(0);continue;}
    const double a=(double)k[((std::size_t)c*3+c)*nnz+(std::size_t)d]+(double)augDiag[(std::size_t)c*nv+i];
    if(!isfinite(a)||!(a>1.e-28)){
      if(allowAxisNull && isfinite(a) && fabs(a)<=1.e-28 &&
          schur_verified_axis_null(i,c,p1Count,nv,nfaces,nnz,row,col,
            k,nullptr,nullptr,nullptr,nullptr,nullptr,0,0,
            faceByBubble,faces,brow,bcol,bx,by,bz)){
        inv[(std::size_t)c*nv+i]=Real(0);
        atomicAdd(nullAccepted,1ULL);
        continue;
      }
      atomicAdd(bad,1ULL);return;
    }
    inv[(std::size_t)c*nv+i]=(Real)(1./a);
  }
}
__global__ void schur_inverse_structured(int nv,
    const std::int32_t*diag,const Real*ax,const Real*ay,const Real*az,
    const int*map,const Real*cor,std::size_t active,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*augDiag,Real*inv,int allowNegative,
    unsigned long long*categoryCounts,int*firstBadEncoded,
    unsigned long long*bad,
    int p1Count,int nfaces,std::size_t nnz,
    const std::int64_t*row,const std::int32_t*col,
    const int*faceByBubble,const hxt5b::TetFacePlan*faces,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    int allowAxisNull,unsigned long long*nullAccepted){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=nv)return;
  const std::size_t q=(std::size_t)diag[i];
  for(int d=0;d<3;++d){
    const bool fixed=(d==2?maskZ[i]:maskXY[i])!=0;
    if(fixed){inv[(std::size_t)d*nv+i]=Real(0);continue;}
    const double v=(double)hxt5d::m3_struct_fetch(d,d,q,ax,ay,az,map,cor,active)
      +(double)augDiag[(std::size_t)d*nv+i];
    if(!isfinite(v)){
      atomicAdd(categoryCounts+0,1ULL); // nonfinite
      atomicCAS(firstBadEncoded,0,3*i+d+1);
      atomicAdd(bad,1ULL);return;
    }
    if(!(v>1.e-28)){
      if(allowAxisNull && fabs(v)<=1.e-28 &&
          schur_verified_axis_null(i,d,p1Count,nv,nfaces,nnz,row,col,
            nullptr,ax,ay,az,map,cor,active,1,
            faceByBubble,faces,brow,bcol,bx,by,bz)){
        inv[(std::size_t)d*nv+i]=Real(0);
        atomicAdd(nullAccepted,1ULL);
        continue;
      }
      atomicAdd(categoryCounts+1,1ULL); // all nonpositive or near-zero
      atomicCAS(firstBadEncoded,0,3*i+d+1);
      if(v< -1.e-28){
        atomicAdd(categoryCounts+2,1ULL); // strictly negative
        if(allowNegative){
          // The physical momentum operator is NOT modified. This is a
          // positive absolute-diagonal approximation ONLY for Schur/AMG.
          inv[(std::size_t)d*nv+i]=(Real)(-1./v);
          atomicAdd(categoryCounts+4,1ULL); // preconditioner-only fallback
          continue;
        }
      }else{
        atomicAdd(categoryCounts+3,1ULL); // zero or extremely small
      }
      atomicAdd(bad,1ULL);return;
    }
    inv[(std::size_t)d*nv+i]=(Real)(1./v);
  }
}
__global__ void schur_scale(int n,const Real*inv,const Real*rhs,Real*out){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)out[i]=inv[i]*rhs[i];
}
__global__ void schur_add_inplace(int n,Real*a,const Real*b,Real alpha){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)a[i]+=alpha*b[i];
}

// NODALS_SCHUR_TRACE_V1: failure-only, read-only diagnostics. No solver mutation.
// The diagnostic uses the same diagonal slot and M3 coefficients as Schur,
// including either full nine-block CSR or structured exact fetch.
struct SchurTraceRecord {
  int velocityDof,component,faceId,cellId,localFace,faceBubble;
  int maskXY,maskZ,cellContainsDof,bEntryFound;
  int tetG[8];
  std::int64_t diagSlot,rowEntries;
  double matrix[9],augmented[3],normal[3],area,bCell[3];
};
__global__ void schur_trace_mark_bad(int nv,std::size_t nnz,
    const std::int32_t*diag,const Real*k,
    const Real*ax,const Real*ay,const Real*az,
    const int*lookup,const Real*delta,std::size_t active,int useStructured,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*augDiag,unsigned char*flags){
  const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(i>=nv)return;
  const std::int64_t q=(std::int64_t)diag[i];
  for(int c=0;c<3;++c){
    if((c==2?maskZ[i]:maskXY[i])!=0){flags[3*(std::size_t)i+c]=0;continue;}
    if(q<0||(std::size_t)q>=nnz){flags[3*(std::size_t)i+c]=1;continue;}
    const double v=(useStructured ?
       (double)hxt5d::m3_struct_fetch(c,c,(std::size_t)q,ax,ay,az,lookup,delta,active):
       (double)k[((std::size_t)c*3+c)*nnz+(std::size_t)q])+
       (double)augDiag[(std::size_t)c*nv+i];
    flags[3*(std::size_t)i+c]=(unsigned char)(!isfinite(v)||!(v>1.e-28));
  }
}
__global__ void schur_trace_gather(int count,const int*encoded,
    int nv,std::size_t nnz,const std::int64_t*row,
    const std::int32_t*diag,const Real*k,
    const Real*ax,const Real*ay,const Real*az,
    const int*lookup,const Real*delta,std::size_t active,int useStructured,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*augDiag,const int*faceByBubble,
    int nfaces,const hxt5b::TetFacePlan*faces,
    const nodals_hxt1::TetVel*tv,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    SchurTraceRecord*out){
  const int t=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(t>=count)return;
  const int i=encoded[t]/3,c=encoded[t]%3;
  SchurTraceRecord r{};
  r.velocityDof=i;r.component=c;r.faceId=faceByBubble?faceByBubble[i]:-1;
  r.cellId=-1;r.localFace=-1;r.faceBubble=-1;
  r.maskXY=maskXY[i];r.maskZ=maskZ[i];
  r.diagSlot=(std::int64_t)diag[i];r.rowEntries=row[i+1]-row[i];
  const bool good=r.diagSlot>=0&&(std::size_t)r.diagSlot<nnz;
  for(int d=0;d<3;++d){
    r.augmented[d]=(double)augDiag[(std::size_t)d*nv+i];
    for(int e=0;e<3;++e){
      double v=NAN;
      if(good){
        const std::size_t q=(std::size_t)r.diagSlot;
        v=useStructured?
          (double)hxt5d::m3_struct_fetch(d,e,q,ax,ay,az,lookup,delta,active):
          (double)k[((std::size_t)d*3+e)*nnz+q];
      }
      r.matrix[3*d+e]=v;
    }
  }
  if(r.faceId>=0&&r.faceId<nfaces){
    const auto f=faces[r.faceId];
    r.cellId=f.cell;r.localFace=(int)f.lf;r.area=f.area;
    for(int d=0;d<3;++d)r.normal[d]=f.n[d];
    const auto cell=tv[f.cell];
    r.faceBubble=cell.g[4+(int)f.lf];
    for(int j=0;j<8;++j){r.tetG[j]=cell.g[j];
      if(cell.g[j]==i)++r.cellContainsDof;}
    for(auto p=brow[f.cell];p<brow[f.cell+1];++p){
      if(bcol[p]==i){++r.bEntryFound;
        r.bCell[0]+=(double)bx[p];
        r.bCell[1]+=(double)by[p];
        r.bCell[2]+=(double)bz[p];}
    }
  }
  out[t]=r;
}

// EXP/VERTEX-STAR-AL-20261115: P1+BF3 velocity-only vertex star.
// A star contains the central P1 scalar DOF and each face bubble whose
// triangle CONTAINS the central vertex. Opposite-face bubbles and the
// P1 values of neighbouring vertices are explicitly excluded.
// Pressure is NOT part of these local solves; global pressure-Schur follows.
__global__ void al_pressure_scale(int np,const Real*invVolume,double gamma,
    const Real*pressure,Real*out,int pin){
  const int c=blockIdx.x*blockDim.x+threadIdx.x;
  if(c<np)out[c]=(c==pin)?Real(0):(Real)(gamma*(double)invVolume[c]*(double)pressure[c]);
}
__global__ void al_diag_accum(int np,int nv,const std::int64_t*row,
    const std::int32_t*col,const Real*bx,const Real*by,const Real*bz,
    const Real*invVol,double gamma,Real*diag,int pin){
  const int c=blockIdx.x*blockDim.x+threadIdx.x;
  if(c>=np||c==pin)return;
  const double scale=gamma*(double)invVol[c];
  for(auto q=row[c];q<row[c+1];++q){
    const int j=col[q];
    atomicAdd(diag+j,(Real)(scale*(double)bx[q]*bx[q]));
    atomicAdd(diag+nv+j,(Real)(scale*(double)by[q]*by[q]));
    atomicAdd(diag+2*(std::size_t)nv+j,(Real)(scale*(double)bz[q]*bz[q]));
  }
}
__global__ void vertex_star_build(int nstar,int nv,std::size_t nnz,
    const std::int64_t*soff,const int*sdofs,const std::int64_t*moff,
    const int*coff,const int*cellids,const int*faceByBubble,
    const hxt5b::TetFacePlan*faces,
    const std::int64_t*arow,const std::int32_t*acol,const Real*k,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*invVolume,double gamma,int pin,Real*allLU,unsigned char*allPivot,
    unsigned long long*bad){
  const int v=blockIdx.x*blockDim.x+threadIdx.x;
  if(v>=nstar)return;
  const std::int64_t offset=soff[v],nloc=soff[v+1]-offset;
  const int nd=(int)(3*nloc);
  if(nloc<1||nd>255){atomicAdd(bad,1ULL);return;}
  Real*L=allLU+moff[v];unsigned char*P=allPivot+3*offset;
  // The matrix storage was zeroed before this launch. Use the same nine-block
  // assembled M3 operator and the EXACT gamma B^T M_P^-1 B element term.
  for(int a=0;a<(int)nloc;++a){
    const int ga=sdofs[offset+a];
    for(auto q=arow[ga];q<arow[ga+1];++q){
      const int gb=acol[q];
      for(int b=0;b<(int)nloc;++b)if(sdofs[offset+b]==gb){
        for(int d=0;d<3;++d)for(int e=0;e<3;++e)
          L[((3*a+d)*nd+3*b+e)]=k[((std::size_t)d*3+e)*nnz+q];
        break;
      }
    }
  }
  if(gamma>0.0){
    for(int ci=coff[v];ci<coff[v+1];++ci){
      const int c=cellids[ci];
      if(c==pin)continue;
      const double weight=gamma*(double)invVolume[c];
      // A cell pressure row is the P0 divergence of this tetrahedron.
      for(auto q=brow[c];q<brow[c+1];++q){
        int a=-1;
        for(int j=0;j<(int)nloc;++j)if(sdofs[offset+j]==bcol[q]){a=j;break;}
        if(a<0)continue;
        const Real ba[3]={bx[q],by[q],bz[q]};
        for(auto t=brow[c];t<brow[c+1];++t){
          int b=-1;
          for(int j=0;j<(int)nloc;++j)if(sdofs[offset+j]==bcol[t]){b=j;break;}
          if(b<0)continue;
          const Real bb[3]={bx[t],by[t],bz[t]};
          for(int d=0;d<3;++d)for(int e=0;e<3;++e)
            L[(3*a+d)*nd+(3*b+e)]+=(Real)(weight*(double)ba[d]*(double)bb[e]);
        }
      }
    }
  }
  // Match existing boundary BF3 completion before factoring.
  for(int a=0;a<(int)nloc;++a){
    const int fi=faceByBubble[sdofs[offset+a]];
    if(fi>=0){
      const auto f=faces[fi];double scale=1.e-20;
      for(int d=0;d<3;++d)scale=fmax(scale,fabs((double)L[(3*a+d)*nd+3*a+d]));
      for(int d=0;d<3;++d)for(int e=0;e<3;++e)
        L[(3*a+d)*nd+3*a+e]+=(Real)(scale*f.n[d]*f.n[e]);
    }
  }
  // Exact fixed-coordinate elimination in reduced BF3 space.
  for(int a=0;a<(int)nloc;++a){
    const int ent=sdofs[offset+a];
    for(int d=0;d<3;++d){
      if((d==2?maskZ[ent]:maskXY[ent])==0)continue;
      const int j=3*a+d;
      for(int t=0;t<nd;++t){L[j*nd+t]=Real(0);L[t*nd+j]=Real(0);}
      L[j*nd+j]=Real(1);
    }
  }
  for(int j=0;j<nd;++j){
    int pivot=j;double m=fabs((double)L[j*nd+j]);
    for(int i=j+1;i<nd;++i){const double z=fabs((double)L[i*nd+j]);
      if(z>m){m=z;pivot=i;}}
    if(!isfinite(m)||m<1.e-28){atomicAdd(bad,1ULL);return;}
    P[j]=(unsigned char)pivot;
    if(pivot!=j)for(int t=0;t<nd;++t){Real z=L[j*nd+t];
      L[j*nd+t]=L[pivot*nd+t];L[pivot*nd+t]=z;}
    for(int i=j+1;i<nd;++i){
      L[i*nd+j]/=L[j*nd+j];const Real f=L[i*nd+j];
      for(int t=j+1;t<nd;++t)L[i*nd+t]-=f*L[j*nd+t];
    }
  }
}
__global__ void vertex_star_apply(int nstar,int nv,
    const std::int64_t*soff,const int*sdofs,const std::int64_t*moff,
    const Real*allLU,const unsigned char*allPivot,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*r,Real*delta,unsigned long long*bad){
  const int v=blockIdx.x*blockDim.x+threadIdx.x;
  if(v>=nstar)return;
  const std::int64_t offset=soff[v];
  const int nloc=(int)(soff[v+1]-offset),nd=3*nloc;
  if(nd>255 || nd<1){atomicAdd(bad,1ULL);return;}
  Real tmp[255];
  for(int a=0;a<nloc;++a){const int gid=sdofs[offset+a];
    for(int d=0;d<3;++d){
      tmp[3*a+d]=(d==2?maskZ[gid]:maskXY[gid])?Real(0):r[(std::size_t)d*nv+gid];
    }
  }
  const Real*L=allLU+moff[v];const unsigned char*P=allPivot+3*offset;
  for(int j=0;j<nd;++j){const int q=P[j];Real z=tmp[j];tmp[j]=tmp[q];tmp[q]=z;}
  for(int j=0;j<nd;++j)for(int t=0;t<j;++t)tmp[j]-=L[j*nd+t]*tmp[t];
  for(int j=nd-1;j>=0;--j){
    for(int t=j+1;t<nd;++t)tmp[j]-=L[j*nd+t]*tmp[t];
    tmp[j]/=L[j*nd+j];
    if(!isfinite((double)tmp[j])){atomicAdd(bad,1ULL);return;}
  }
  for(int a=0;a<nloc;++a){const int gid=sdofs[offset+a];
    for(int d=0;d<3;++d){
      if((d==2?maskZ[gid]:maskXY[gid])==0)
        atomicAdd(delta+(std::size_t)d*nv+gid,tmp[3*a+d]);
    }
  }
}


// EXP/CELL-VANKA-AL: explicit augmented M3 CSR, same global/local operator.
// A_gamma=A+gamma B^T diag(1/vol) B in the reduced BF3 coordinates.
// Each pressure P0 row belongs to one tet, hence every B_i B_j contribution
// belongs to that tetra's 8-by-8 velocity scalar adjacency graph.
// Omit pin row because the pinned pressure equation replaces continuity there.
// kAug starts as a device-to-device copy of the assembled unaugmented nine-block A.
__global__ void al_assemble_m3_csr(int np,int pin,std::size_t nnz,
    const nodals_hxt1::TetVel*tv,
    const std::int64_t*arow,const std::int32_t*acol,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    const Real*invVol,double gamma,Real*kAug,unsigned long long*bad){
  const int c=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(c>=np||c==pin)return;
  const auto cell=tv[c];
  Real v[8][3]{};
  for(auto q=brow[c];q<brow[c+1];++q){
    const int col=bcol[q];int a=-1;
    for(int j=0;j<8;++j)if(cell.g[j]==col){a=j;break;}
    if(a<0){
      if(bx[q]!=Real(0)||by[q]!=Real(0)||bz[q]!=Real(0)){atomicAdd(bad,1ULL);return;}
      continue;
    }
    v[a][0]+=bx[q];v[a][1]+=by[q];v[a][2]+=bz[q];
  }
  const double w=gamma*(double)invVol[c];
  if(!isfinite(w)||!(w>0)){atomicAdd(bad,1ULL);return;}
  for(int a=0;a<8;++a){
    const int i=cell.g[a];
    for(int b=0;b<8;++b){
      const int j=cell.g[b];
      // CSR column order is not assumed: scan the exact M3 scalar graph.
      std::int64_t z=-1;
      for(auto q=arow[i];q<arow[i+1];++q)if(acol[q]==j){z=q;break;}
      if(z<0){
        // A genuinely nonzero missing entry would invalidate CSR augmentation.
        bool nonzero=false;
        for(int d=0;d<3;++d)for(int e=0;e<3;++e)
          nonzero|=(v[a][d]!=Real(0)&&v[b][e]!=Real(0));
        if(nonzero)atomicAdd(bad,1ULL);
        continue;
      }
      for(int d=0;d<3;++d)for(int e=0;e<3;++e){
        const double term=w*(double)v[a][d]*(double)v[b][e];
        if(term!=0.0)atomicAdd(kAug+((std::size_t)d*3+e)*nnz+(std::size_t)z,(Real)term);
      }
    }
  }
}

// Restricted coupled residual, identical to apply() on selected rows.
// Full CSR path only; structured M3 uses the original full action fallback.
__global__ void color_velocity_residual(int count,int nv,std::size_t nnz,
    const int*ids,const nodals_hxt1::TetVel*tv,
    const std::int64_t*row,const std::int32_t*col,const Real*k,
    const std::int64_t*trow,const std::int64_t*tslot,const int*tcell,
    const Real*bx,const Real*by,const Real*bz,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const Real*rhs,const Real*x,Real*r){
  const int lane=blockIdx.x*blockDim.x+threadIdx.x;
  const int nrows=ids?8*count:count;
  if(lane>=nrows)return;
  const int i=ids?tv[ids[lane/8]].g[lane%8]:lane;
  double sum[3]={0,0,0},bt[3]={0,0,0};
  for(auto q=row[i];q<row[i+1];++q){
    const int j=col[q];const double x0=x[j],x1=x[(std::size_t)nv+j],x2=x[2*(std::size_t)nv+j];
    for(int d=0;d<3;++d)sum[d]+=(double)k[((std::size_t)d*3+0)*nnz+q]*x0+
      (double)k[((std::size_t)d*3+1)*nnz+q]*x1+
      (double)k[((std::size_t)d*3+2)*nnz+q]*x2;
  }
  for(auto q=trow[i];q<trow[i+1];++q){
    const auto s=tslot[q];const double v=x[3*(std::size_t)nv+tcell[q]];
    bt[0]+=(double)bx[s]*v;bt[1]+=(double)by[s]*v;bt[2]+=(double)bz[s]*v;
  }
  for(int d=0;d<3;++d){
    const auto g=(std::size_t)d*nv+i;
    const Real au=(d==2?maskZ[i]:maskXY[i])?Real(0):(Real)sum[d];
    r[g]=rhs[g]-(au-(Real)bt[d]);
  }
}
__global__ void color_pressure_residual(int count,int nv,int pin,const int*ids,
    const std::int64_t*row,const std::int32_t*col,
    const Real*bx,const Real*by,const Real*bz,const Real*rhs,const Real*x,Real*r){
  const int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=count)return;
  const int c=ids?ids[j]:j;
  const auto g=3*(std::size_t)nv+c;
  if(c==pin){r[g]=rhs[g]-x[g];return;}
  Real sum=0;
  for(auto q=row[c];q<row[c+1];++q){const int i=col[q];
    sum+=bx[q]*x[i]+by[q]*x[(std::size_t)nv+i]+bz[q]*x[2*(std::size_t)nv+i];}
  r[g]=rhs[g]-sum;
}
// Project only the DOFs just updated by this color. The Q projection is
// independent for each boundary face bubble; all other DOFs already satisfy Q.
__global__ void color_project(int count,int nv,const int*ids,const nodals_hxt1::TetVel*tv,
    const int*faceByBubble,const hxt5b::TetFacePlan*faces,
    const unsigned char*maskXY,const unsigned char*maskZ,Real*x){
  const int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=8*count)return;
  const int i=tv[ids[j/8]].g[j%8];
  const int f=faceByBubble[i];
  if(f>=0){const auto face=faces[f];const double nx=face.n[0],ny=face.n[1],nz=face.n[2];
    const auto iy=(std::size_t)nv+i,iz=2*(std::size_t)nv+i;
    const double bn=nx*(double)x[i]+ny*(double)x[iy]+nz*(double)x[iz];
    x[i]=(Real)((double)x[i]-nx*bn);x[iy]=(Real)((double)x[iy]-ny*bn);x[iz]=(Real)((double)x[iz]-nz*bn);
  }
  if(maskXY[i]){x[i]=Real(0);x[(std::size_t)nv+i]=Real(0);}
  if(maskZ[i])x[2*(std::size_t)nv+i]=Real(0);
}
struct SolveResult {int its=0,cycles=0;double initial=0,final=0,rel=0,initialContinuity=0,finalContinuity=0,initialVelocity=0,finalVelocity=0;bool ok=false;};
// NODALS_VANKA_COLOR_V1: host topology, pressure is unique per tet.
struct PatchColorPlan { std::vector<int> offsets, cells; };
inline PatchColorPlan make_patch_colors(const std::vector<nodals_hxt1::TetVel>&tv,int nv){
  if(nv<=0||tv.empty())throw std::runtime_error("empty Vanka topology");
  const int nt=(int)tv.size();
  std::vector<std::vector<int>> used((std::size_t)nv),groups;
  std::vector<int> stamp((std::size_t)nt,-1);
  for(int c=0;c<nt;++c){
    for(int a=0;a<8;++a){
      const int g=tv[c].g[a];
      if(g<0||g>=nv)throw std::runtime_error("Vanka color invalid velocity DOF");
      for(int b=0;b<a;++b)if(tv[c].g[b]==g)throw std::runtime_error("Vanka patch duplicate velocity DOF");
      for(int col:used[g])stamp[col]=c;
    }
    int col=0;while(col<(int)groups.size()&&stamp[col]==c)++col;
    if(col==(int)groups.size())groups.emplace_back();
    groups[col].push_back(c);
    for(int a=0;a<8;++a)used[tv[c].g[a]].push_back(col);
  }
  PatchColorPlan plan;plan.offsets.push_back(0);
  std::vector<int> seen((std::size_t)nv,-1),patchSeen((std::size_t)nt,0);
  for(int col=0;col<(int)groups.size();++col){
    for(int c:groups[col]){
      if(++patchSeen[c]!=1)throw std::runtime_error("Vanka color duplicate patch");
      for(int a=0;a<8;++a){const int g=tv[c].g[a];
        if(seen[g]==col)throw std::runtime_error("Vanka color shared velocity DOF");
        seen[g]=col;
      }
      plan.cells.push_back(c);
    }
    plan.offsets.push_back((int)plan.cells.size());
  }
  if((int)plan.cells.size()!=nt)throw std::runtime_error("Vanka color incomplete coverage");
  return plan;
}
struct Workspace {
  int nv,np,n,ntet,nstars,restart,mode,localIts,localRestart;double alGamma;
  // nstars == number of original P1 mesh vertices; remaining DOFs are BF3.
  const int* mfFaceByBubble=nullptr;
  const hxt5d::M3StructuredVector* structured=nullptr;
  bool fp32Requested=false,fp32Active=false;
  int sweepMode=0; // 0 additive, 1 forward multicolor, 2 forward+reverse
  std::vector<int> colorOffsets;
  Dev<int> colorCells,colorBTCell;
  Dev<std::int64_t> colorBTRow,colorBTSlot;
  bool colorResidualAudited=false;
  bool alCsrAudited=false; // NODALS_AL_MF_SUPG_V1: once per workspace, including restart stages
  Dev<Real> patchLU,patchAinvB,patchSchur,src,x,b,ax,bt,vankaDelta,vankaR,
    vankaAz,xOld,schurInv,schurV,schurBt,schurBU,schurRhs,schurResidual,schurDp,schurStep,schurFineAx;
  Dev<float> patchLU32;
  Dev<unsigned char> piv,starPivot;
  Dev<int> cover,starDofs,starCellOffsets,starCells;
  Dev<std::int64_t> starOffsets,starMatrixOffsets;
  Dev<Real> starLU,alInvVolume,alPressure,alBt,alDiag,alAugK;
  Dev<unsigned long long> bad;
  hxt4a::Reducer<Real> red,redP,redU;
  hxt5e::Workspace krylov;
  Workspace(int nv_,int np_,int ntet_,int restart_,int mode_,int localIts_,int localRestart_,
      const nodals_hxt1::HostMesh&mesh,double gamma,bool useFp32=false,int sweepMode_=0):
    nv(nv_),np(np_),n(3*nv_+np_),ntet(ntet_),nstars((int)mesh.h.nv),restart(restart_),
    mode(mode_),localIts(localIts_),localRestart(localRestart_),alGamma(gamma),
    fp32Requested(useFp32),fp32Active(useFp32 && mode_!=3),sweepMode(sweepMode_),
    red(n),redP(np_),redU(3*nv_),krylov(n,restart_){
    if(sweepMode<0||sweepMode>2)throw std::runtime_error("invalid Vanka sweep mode");
    if(sweepMode){
      if(mode==3)throw std::runtime_error("multicolor Vanka requires a cell patch solver");
      if(np!=ntet||mesh.tetVel.size()!=(std::size_t)ntet||mesh.tetPressure.size()!=(std::size_t)ntet)
        throw std::runtime_error("multicolor Vanka requires one pressure per tet");
      for(int i=0;i<ntet;++i)if(mesh.tetPressure[i]!=i)throw std::runtime_error("multicolor Vanka requires identity pressure numbering");
      auto plan=make_patch_colors(mesh.tetVel,nv);
      colorOffsets=plan.offsets;colorCells.upload(plan.cells);
      int smallest=ntet,largest=0;
      for(std::size_t i=1;i<colorOffsets.size();++i){const int ncol=colorOffsets[i]-colorOffsets[i-1];
        smallest=std::min(smallest,ncol);largest=std::max(largest,ncol);}
      std::printf("NODALS_GPU_VANKA_COLOR_PLAN colors=%zu patches=%d minColorSize=%d maxColorSize=%d disjoint=ALL_8_VELOCITY_DOFS pressure=UNIQUE audit=PASS\n",
        colorOffsets.size()-1,ntet,smallest,largest);
    }
    if(mode!=3 && mode!=4){
      const std::size_t entries=(std::size_t)ntet*(mode==0?V*V:FV*FV);
      if(fp32Active)patchLU32.allocate_zeros(entries);
      else patchLU.allocate_zeros(entries);
    }
    // Coupled local GMRES does not use the block-LU Schur auxiliary arrays
    // or pivots. Do not allocate them on the fastest high-memory route.
    if(mode==0){patchAinvB.allocate_zeros((std::size_t)ntet*V);
      patchSchur.allocate_zeros(ntet);}
    if(mode==0||mode==1)piv.allocate_zeros((std::size_t)ntet*(mode==0?V:FV));
    if(mode==3){
      // Build exact P1+BF3 star topology on host, once per mesh. Each star
      // includes central P1 and 3 BF3 faces per incident tet, NEVER its
      // opposite face; neither adjacent P1 values nor patch pressure.
      std::vector<std::vector<int>> cells(nstars),dofs(nstars);
      for(int c=0;c<ntet;++c){
        const auto&t=mesh.tetVel[(std::size_t)c];
        for(int j=0;j<4;++j){const int v=t.g[j];
          if(v<0||v>=nstars)throw std::runtime_error("vertex-star bad vertex");
          cells[v].push_back(c);dofs[v].push_back(v);
          for(int f=0;f<4;++f)if(f!=j)dofs[v].push_back(t.g[4+f]);
        }
      }
      std::vector<std::int64_t> so((std::size_t)nstars+1,0),mo((std::size_t)nstars+1,0);
      std::vector<int> co((std::size_t)nstars+1,0),d,ct,count((std::size_t)nv,0);
      int largest=0;
      for(int v=0;v<nstars;++v){
        auto &a=dofs[v];std::sort(a.begin(),a.end());
        a.erase(std::unique(a.begin(),a.end()),a.end());
        if(a.empty()||a.size()>85)throw std::runtime_error("unsupported vertex-star size");
        for(const int g:a){if(g<0||g>=nv)throw std::runtime_error("vertex-star bad velocity DOF");
          ++count[(std::size_t)g];}
        largest=std::max(largest,(int)a.size());
        d.insert(d.end(),a.begin(),a.end());
        ct.insert(ct.end(),cells[v].begin(),cells[v].end());
        so[v+1]=(std::int64_t)d.size();co[v+1]=(int)ct.size();
        const std::int64_t nd=3*(std::int64_t)a.size();
        mo[v+1]=mo[v]+nd*nd;
      }
      starOffsets.upload(so);starMatrixOffsets.upload(mo);
      starDofs.upload(d);starCellOffsets.upload(co);starCells.upload(ct);
      starPivot.allocate_zeros((std::size_t)3*d.size());
      starLU.allocate_zeros((std::size_t)mo.back());
      cover.upload(count);
      std::printf("NODALS_GPU_VERTEX_STAR patches=%d maxScalar=%d maxVelocity=%d "
        "packedMatrixMiB=%.3f bf3OuterFaces=EXCLUDED pressureDOFs=0 status=EXPERIMENTAL\n",
        nstars,largest,3*largest,(double)mo.back()*sizeof(Real)/1048576.);
    }else if(mode==4){
      // Fixed topology: compute multiplicity once on host, not every Picard.
      std::vector<int> counts((std::size_t)nv,0);
      for(const auto& t:mesh.tetVel)for(int a=0;a<8;++a){
        if(t.g[a]<0||t.g[a]>=nv)throw std::runtime_error("matrix-free Vanka invalid DOF");
        ++counts[(std::size_t)t.g[a]];
      }
      cover.upload(counts);
    }else cover.allocate_zeros(nv);
    if(gamma>0){
      if(mesh.tetGeom.size()!=(std::size_t)np)throw std::runtime_error("AL requires one P0 per tetrahedron");
      std::vector<Real> iv((std::size_t)np);
      for(int c=0;c<np;++c){const double vol=mesh.tetGeom[(std::size_t)c].volume;
        if(!(vol>0)||!std::isfinite(vol))throw std::runtime_error("AL invalid cell volume");
        if(mesh.tetPressure[(std::size_t)c]!=c)throw std::runtime_error("AL expects pressure cell numbering");
        iv[(std::size_t)c]=(Real)(1./vol);
      }
      alInvVolume.upload(iv);
      alPressure.allocate_zeros(np);alBt.allocate_zeros(3*(std::size_t)nv);
    }
    // Zero diagonal is a valid no-AL input to Schur diagonal update.
    alDiag.allocate_zeros(3*(std::size_t)nv);
    bad.allocate_zeros(1);
    src.allocate_zeros(np);
    x.allocate_zeros(n);b.allocate_zeros(n);ax.allocate_zeros(n);xOld.allocate_zeros(n);
    bt.allocate_zeros(3*(std::size_t)nv);
    vankaDelta.allocate_zeros(n);vankaR.allocate_zeros(n);vankaAz.allocate_zeros(n);
    // Dedicated experimental pressure-correction buffers; allocated only
    // once per workspace, not per FGMRES application.
    schurInv.allocate_zeros(3*(std::size_t)nv);
    schurV.allocate_zeros(3*(std::size_t)nv);
    schurBt.allocate_zeros(3*(std::size_t)nv);
    schurBU.allocate_zeros(np);
    schurRhs.allocate_zeros(np);schurResidual.allocate_zeros(np);
    schurDp.allocate_zeros(np);schurStep.allocate_zeros(np);
    schurFineAx.allocate_zeros(np);
    std::printf("NODALS_GPU_VANKA_WORKSPACE unknowns=%d patches=%d "
      "local=%s localIts=%d localRestart=%d matrixMiB=%.3f krylovMiB=%.3f "
      "precision=FP64\n",n,ntet,
      (mode==0?"BLOCK_A24_LU_P_SCHUR":(mode==1?"FULL_25_LU":(mode==2?"LOCAL_GMRES_FIXED":(mode==4?"LOCAL_GMRES_MATRIXFREE_FP32":"VELOCITY_VERTEX_STAR_LU")))),
      localIts,localRestart,mode==3?(double)starLU.n*sizeof(Real)/1048576.:
        ((double)patchLU.n*sizeof(Real)+(double)patchLU32.n*sizeof(float)+
         (double)patchAinvB.n*sizeof(Real)+(double)patchSchur.n*sizeof(Real)+
         (double)piv.n*sizeof(unsigned char))/1048576.,
      (double)(2*restart+3)*n*sizeof(Real)/1048576.);
    std::printf("NODALS_GPU_VANKA_PATCH_PRECISION requested=%s active=%s "
      "matrixBytes=%zu blockAuxBytes=%zu status=EXPERIMENTAL\n",
      fp32Requested?"fp32":"fp64",fp32Active?"fp32":"fp64",
      patchLU.n*sizeof(Real)+patchLU32.n*sizeof(float),
      patchAinvB.n*sizeof(Real)+patchSchur.n*sizeof(Real)+piv.n);
    if(mode==4)std::printf("NODALS_GPU_VANKA_MATRIXFREE enabled=1 "
      "patchMatrixBytes=0 coefficients=GLOBAL_M3_CSR_FP64_CAST_TO_FP32 "
      "localKrylov=FP64_SMALL_RESTART geometryCover=HOST_ONCE "
      "assembly=NONE status=EXPERIMENTAL\n");
    stage6_mem::tag(patchLU.p,"mono/vanka_patch_fp64");
    stage6_mem::tag(patchLU32.p,"mono/vanka_patch_fp32");
    stage6_mem::tag(patchAinvB.p,"mono/block_ainvb");
    stage6_mem::tag(patchSchur.p,"mono/block_schur");
    stage6_mem::tag(krylov.V,"mono/fgmres_V_fp64");
    stage6_mem::tag(krylov.Z,"mono/fgmres_Z_fp64");
    stage6_mem::snapshot("after_mono_workspace_allocation",16);
  }
  // Exact global augmentation is assembled in a PRIVATE nine-block CSR copy.
  // The original M3 momentum matrix is never modified; gamma=0 uses precisely
  // the pre-existing code path. Every local 24x24 cell Vanka block is then
  // restricted from this same augmented matrix, not an own-cell-only B^T B.
  const Real* augmented_matrix(const hxt5d::S22D4DOperator&op,
      hxt4a::BDevice<Real>&B,const nodals_hxt1::TetVel*tv,int pin,const Real*k){
    if(!(alGamma>0.0)||(mode!=0 && mode!=4))return k;
    const std::size_t elems=9*(std::size_t)op.A.nnz;
    if(alAugK.n==0)alAugK.allocate_zeros(elems);
    if(alAugK.n!=elems)
      throw std::runtime_error("GPU cell AL momentum CSR size changed mid-run");
    HXT1_CUDA(cudaMemcpy(alAugK.p,k,elems*sizeof(Real),cudaMemcpyDeviceToDevice));
    HXT1_CUDA(cudaMemset(bad.p,0,sizeof(unsigned long long)));
    al_assemble_m3_csr<<<(np+127)/128,128>>>(np,pin,op.A.nnz,tv,
      op.A.row.p,op.A.col.p,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
      alInvVolume.p,alGamma,alAugK.p,bad.p);
    HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
    unsigned long long failures=0;
    HXT1_CUDA(cudaMemcpy(&failures,bad.p,sizeof(failures),cudaMemcpyDeviceToHost));
    if(failures)throw std::runtime_error("GPU cell AL CSR assembly missing B^TB entries/invalid divergence: "
      +std::to_string(failures));
    return alAugK.p;
  }
  void build(const hxt5d::S22D4DOperator&op,hxt4a::BDevice<Real>&B,
      const int*faceByBubble,const nodals_hxt1::TetVel*tv,int pin,const Real*k){
    // Diagnostic mapping is needed by Schur for every local Vanka variant.
    mfFaceByBubble=faceByBubble;
    HXT1_CUDA(cudaMemset(bad.p,0,sizeof(unsigned long long)));
    if(mode==4){
      // No local patch matrix exists. Momentum M3 and divergence B are
      // already assembled by the unchanged solver at this Picard step.
      mfFaceByBubble=faceByBubble;
      return;
    }
    if(mode!=3){
      if(fp32Active)HXT1_CUDA(cudaMemset(patchLU32.p,0,patchLU32.n*sizeof(float)));
      else HXT1_CUDA(cudaMemset(patchLU.p,0,patchLU.n*sizeof(Real)));
      HXT1_CUDA(cudaMemset(cover.p,0,cover.n*sizeof(int)));
      cover_init<<<(ntet+127)/128,128>>>(ntet,tv,cover.p);
    }
    if(mode==3){
      HXT1_CUDA(cudaMemset(starLU.p,0,starLU.n*sizeof(Real)));
      vertex_star_build<<<(nstars+63)/64,64>>>(nstars,nv,op.A.nnz,
        starOffsets.p,starDofs.p,starMatrixOffsets.p,
        starCellOffsets.p,starCells.p,faceByBubble,op.faces,
        op.A.row.p,op.A.col.p,k,B.row.p,B.col.p,
        B.bx.p,B.by.p,B.bz.p,op.xy,op.fixed,
        alInvVolume.p,alGamma,pin,starLU.p,starPivot.p,bad.p);
    }else if(mode==0){
      if(fp32Active)build_patches<float><<<(ntet+127)/128,128>>>(ntet,nv,pin,op.A.nnz,tv,
        op.A.row.p,op.A.col.p,k,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
        op.xy,op.fixed,faceByBubble,op.faces,
        patchLU32.p,piv.p,patchAinvB.p,patchSchur.p,bad.p);
      else build_patches<Real><<<(ntet+127)/128,128>>>(ntet,nv,pin,op.A.nnz,tv,
        op.A.row.p,op.A.col.p,k,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
        op.xy,op.fixed,faceByBubble,op.faces,
        patchLU.p,piv.p,patchAinvB.p,patchSchur.p,bad.p);
    }else{
      if(fp32Active)build_patches_coupled<float><<<(ntet+127)/128,128>>>(ntet,nv,pin,op.A.nnz,tv,
        op.A.row.p,op.A.col.p,k,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
        op.xy,op.fixed,faceByBubble,op.faces,
        patchLU32.p,piv.p,mode==1,bad.p);
      else build_patches_coupled<Real><<<(ntet+127)/128,128>>>(ntet,nv,pin,op.A.nnz,tv,
        op.A.row.p,op.A.col.p,k,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
        op.xy,op.fixed,faceByBubble,op.faces,
        patchLU.p,piv.p,mode==1,bad.p);
    }
    HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
    unsigned long long failures=0;
    HXT1_CUDA(cudaMemcpy(&failures,bad.p,sizeof(failures),cudaMemcpyDeviceToHost));
    if(failures && fp32Active){
      // Deterministic, persistent WHOLE-PRECONDITIONER fallback. Do not
      // silently accept overflow or a failed FP32 pivot. FP64 operator stays
      // untouched. The fallback may require additional device memory.
      std::printf("NODALS_GPU_VANKA_FP32_FALLBACK buildFailures=%llu "
        "action=REBUILD_ALL_PATCHES_FP64 status=SAFE_FALLBACK\n",failures);
      fp32Active=false;
      patchLU32.release();
      patchLU.allocate_zeros((std::size_t)ntet*(mode==0?V*V:FV*FV));
      stage6_mem::tag(patchLU.p,"mono/vanka_patch_fp64_fallback");
      build(op,B,faceByBubble,tv,pin,k);
      return;
    }
    if(failures)throw std::runtime_error("GPU Vanka/star patch LU failed/invalid locality: "+std::to_string(failures));
  }
  void apply(const hxt5d::S22D4DOperator&op,hxt4a::BDevice<Real>&B,
      const Real*k,int pin,const Real*in,Real*out){
    if(structured)hxt5d::m3_struct_spmv<<<(nv+255)/256,256>>>(nv,op.A.nnz,
      op.A.row.p,op.A.col.p,op.v0,op.v1,op.v2,
      structured->lookup.p,structured->delta.p,structured->active,
      in,out,op.xy,op.fixed);
    else hxt5d::m3_spmv<<<(nv+255)/256,256>>>(nv,op.A.nnz,
      op.A.row.p,op.A.col.p,k,in,out,op.xy,op.fixed);
    hxt4a::BT_apply(B,in+3*(std::size_t)nv,bt.p,bt.p+nv,bt.p+2*(std::size_t)nv);
    sub_bt<<<(nv+255)/256,256>>>(nv,out,bt.p,bt.p+nv,bt.p+2*(std::size_t)nv);
    if(alGamma>0 && mode==3){
      hxt4a::B_apply(B,in,in+nv,in+2*(std::size_t)nv,alPressure.p);
      al_pressure_scale<<<(np+255)/256,256>>>(np,alInvVolume.p,alGamma,
        alPressure.p,alPressure.p,pin);
      hxt4a::BT_apply(B,alPressure.p,alBt.p,alBt.p+nv,alBt.p+2*(std::size_t)nv);
      schur_velocity_project(op,alBt.p);
      schur_add_inplace<<<(3*nv+255)/256,256>>>(3*nv,out,alBt.p,Real(1));
    }
    hxt4a::B_apply(B,in,in+nv,in+2*(std::size_t)nv,out+3*(std::size_t)nv);
    pin_equation<<<1,1>>>(nv,pin,in,out);
    HXT1_CUDA(cudaGetLastError());
  }
  double true_residual(const hxt5d::S22D4DOperator&op,hxt4a::BDevice<Real>&B,
      const Real*k,int pin){
    apply(op,B,k,pin,x.p,ax.p);
    residual<<<(n+255)/256,256>>>(n,b.p,ax.p,krylov.r);
    HXT1_CUDA(cudaGetLastError());return red.norm(krylov.r);
  }
  void trace_failed_schur_diagonals(const hxt5d::S22D4DOperator&op,
      const hxt4a::BDevice<Real>&B,const Real*k){
    const char*enabled=std::getenv("NODALS_SCHUR_TRACE_BAD");
    if(!enabled||std::string(enabled)!="1")return;
    if(!mfFaceByBubble){
      std::printf("NODALS_SCHUR_TRACE_ERROR reason=NO_FACE_BUBBLE_MAP\n");return;
    }
    const bool useStructured=structured!=nullptr;
    const Real*ax=useStructured?op.v0:nullptr;
    const Real*ay=useStructured?op.v1:nullptr;
    const Real*az=useStructured?op.v2:nullptr;
    const int*map=useStructured?structured->lookup.p:nullptr;
    const Real*delta=useStructured?structured->delta.p:nullptr;
    const std::size_t active=useStructured?structured->active:0;
    Dev<unsigned char> dflags;
    dflags.allocate_zeros(3ull*(std::size_t)nv);
    schur_trace_mark_bad<<<(nv+255)/256,256>>>(nv,op.A.nnz,
      op.A.diagPos.p,k,ax,ay,az,map,delta,active,(int)useStructured,
      op.xy,op.fixed,alDiag.p,dflags.p);
    HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
    std::vector<unsigned char> flags(3ull*(std::size_t)nv);
    HXT1_CUDA(cudaMemcpy(flags.data(),dflags.p,flags.size(),cudaMemcpyDeviceToHost));
    std::vector<int> pairs;
    int total=0;
    for(int i=0;i<nv;++i)for(int c=0;c<3;++c){
      if(flags[3ull*(std::size_t)i+c]){
        ++total;if(pairs.size()<128)pairs.push_back(3*i+c);
      }
    }
    std::printf("NODALS_SCHUR_TRACE_BEGIN pairs=%d shown=%zu "
       "nv=%d p1Vertices=%d representation=%s strictGate=UNCHANGED\n",
       total,pairs.size(),nv,nstars,useStructured?"STRUCTURED_M3":"FULL_M3");
    if(!pairs.empty()){
      Dev<int> selected;
      selected.upload(pairs);
      Dev<SchurTraceRecord> deviceRecords;
      deviceRecords.allocate_zeros(pairs.size());
      schur_trace_gather<<<(int(pairs.size())+127)/128,128>>>(
        (int)pairs.size(),selected.p,nv,op.A.nnz,
        op.A.row.p,op.A.diagPos.p,k,ax,ay,az,map,delta,active,
        (int)useStructured,op.xy,op.fixed,alDiag.p,mfFaceByBubble,
        op.nfaces,op.faces,op.tvel,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
        deviceRecords.p);
      HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
      std::vector<SchurTraceRecord> records(pairs.size());
      HXT1_CUDA(cudaMemcpy(records.data(),deviceRecords.p,
        records.size()*sizeof(SchurTraceRecord),cudaMemcpyDeviceToHost));
      for(const auto&r:records){
        const double n2=r.normal[0]*r.normal[0]+
           r.normal[1]*r.normal[1]+r.normal[2]*r.normal[2];
        const double pcc=1.-r.normal[r.component]*r.normal[r.component];
        const double diag=r.matrix[3*r.component+r.component]+
                           r.augmented[r.component];
        double an[3]={};
        for(int d=0;d<3;++d)for(int e=0;e<3;++e)
          an[d]+=r.matrix[3*d+e]*r.normal[e];
        const double anNorm=std::sqrt(an[0]*an[0]+an[1]*an[1]+an[2]*an[2]);
        std::printf("NODALS_SCHUR_TRACE_DOF dof=%d component=%d type=%s "
          "maskXY=%d maskZ=%d diagSlot=%lld rowEntries=%lld "
          "rawDiag=%.17e augDiag=%.17e totalDiag=%.17e "
          "face=%d ownerTet=%d localFace=%d bubbleOfFace=%d "
          "tetContainsDof=%d faceArea=%.17e "
          "normal=(%.17e,%.17e,%.17e) normalNorm2=%.17e "
          "tangentProjCC=%.17e Anorm=%.17e "
          "block=[%.17e,%.17e,%.17e;%.17e,%.17e,%.17e;%.17e,%.17e,%.17e] "
          "bOwnerTet=(%.17e,%.17e,%.17e) bEntries=%d "
          "tetG=(%d,%d,%d,%d,%d,%d,%d,%d)\n",
          r.velocityDof,r.component,r.velocityDof<nstars?"P1":"BF3",
          r.maskXY,r.maskZ,(long long)r.diagSlot,(long long)r.rowEntries,
          r.matrix[3*r.component+r.component],r.augmented[r.component],diag,
          r.faceId,r.cellId,r.localFace,r.faceBubble,r.cellContainsDof,r.area,
          r.normal[0],r.normal[1],r.normal[2],n2,pcc,anNorm,
          r.matrix[0],r.matrix[1],r.matrix[2],r.matrix[3],r.matrix[4],
          r.matrix[5],r.matrix[6],r.matrix[7],r.matrix[8],
          r.bCell[0],r.bCell[1],r.bCell[2],r.bEntryFound,
          r.tetG[0],r.tetG[1],r.tetG[2],r.tetG[3],
          r.tetG[4],r.tetG[5],r.tetG[6],r.tetG[7]);
      }
    }
    std::printf("NODALS_SCHUR_TRACE_END pairs=%d listed=%zu strictFailure=RETAINED\n",
                total,pairs.size());
  }
  void prepare_global_schur(const hxt5d::S22D4DOperator&op,
      hxt4a::BDevice<Real>&B,const Real*k,hxt4c::HybridAMG<Real>&PC,int pin){
    HXT1_CUDA(cudaMemset(bad.p,0,sizeof(unsigned long long)));
    HXT1_CUDA(cudaMemset(alDiag.p,0,alDiag.n*sizeof(Real)));
    if(alGamma>0 && mode==3)al_diag_accum<<<(np+127)/128,128>>>(np,nv,
       B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
       alInvVolume.p,alGamma,alDiag.p,pin);
    // Diagnostic/experimental robust Schur diagonal for irregular meshes.
    // STRICT remains the default. ABS_NEGATIVE modifies only the Schur
    // preconditioner inverse; it NEVER changes the assembled momentum A.
    const char* diagEnv=std::getenv("NODALS_SCHUR_DIAG_POLICY");
    const std::string diagPolicy=diagEnv?diagEnv:"strict";
    if(diagPolicy!="strict" && diagPolicy!="abs_negative" &&
       diagPolicy!="bf3_axis_null")
      throw std::runtime_error("NODALS_SCHUR_DIAG_POLICY requires strict, abs_negative or bf3_axis_null");
    const int allowNegative=diagPolicy=="abs_negative"?1:0;
    const int allowAxisNull=diagPolicy=="bf3_axis_null"?1:0;
    Dev<unsigned long long> axisNullAccepted;
    axisNullAccepted.allocate_zeros(1);
    Dev<unsigned long long> diagCounts;
    Dev<int> firstBadEncoded;
    if(structured){
      diagCounts.allocate_zeros(5);
      firstBadEncoded.allocate_zeros(1);
      schur_inverse_structured<<<(nv+255)/256,256>>>(nv,
        op.A.diagPos.p,op.v0,op.v1,op.v2,structured->lookup.p,
        structured->delta.p,structured->active,op.xy,op.fixed,alDiag.p,
        schurInv.p,allowNegative,diagCounts.p,firstBadEncoded.p,bad.p,
        nstars,op.nfaces,op.A.nnz,op.A.row.p,op.A.col.p,
        mfFaceByBubble,op.faces,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
        allowAxisNull,axisNullAccepted.p);
    }else schur_inverse_diagonal<<<(nv+255)/256,256>>>(nv,op.A.nnz,
      op.A.row.p,op.A.col.p,k,op.xy,op.fixed,alDiag.p,schurInv.p,bad.p,
      nstars,op.nfaces,mfFaceByBubble,op.faces,
      B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
      allowAxisNull,axisNullAccepted.p);
    HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
    unsigned long long failures=0;
    HXT1_CUDA(cudaMemcpy(&failures,bad.p,sizeof(failures),cudaMemcpyDeviceToHost));
    if(structured){
      unsigned long long categories[5]={0,0,0,0,0};
      int badIndex=0;
      HXT1_CUDA(cudaMemcpy(categories,diagCounts.p,sizeof(categories),cudaMemcpyDeviceToHost));
      HXT1_CUDA(cudaMemcpy(&badIndex,firstBadEncoded.p,sizeof(badIndex),cudaMemcpyDeviceToHost));
      if(categories[0]||categories[1])
        std::printf("NODALS_SCHUR_DIAG_AUDIT policy=%s nonfinite=%llu "
          "nonpositive=%llu negative=%llu zero_or_tiny=%llu "
          "regularized=%llu firstBadVertex=%d firstBadComponent=%d "
          "unresolved=%llu status=%s\n",
          diagPolicy.c_str(),categories[0],categories[1],categories[2],categories[3],
          categories[4],badIndex?(badIndex-1)/3:-1,
          badIndex?(badIndex-1)%3:-1,failures,failures?"FAIL":"PASS");
    }
    if(allowAxisNull){
      unsigned long long accepted=0;
      HXT1_CUDA(cudaMemcpy(&accepted,axisNullAccepted.p,sizeof(accepted),cudaMemcpyDeviceToHost));
      std::printf("NODALS_SCHUR_BF3_AXIS_NULL_AUDIT policy=bf3_axis_null "
        "verifiedEliminated=%llu unresolved=%llu status=%s\n",
        accepted,failures,failures?"FAIL":"PASS");
    }
    if(failures)trace_failed_schur_diagonals(op,B,k);
    if(failures)throw std::runtime_error("GPU Vanka-Schur invalid frozen momentum diagonal: "+std::to_string(failures));
    // Refresh the existing global Schur AMG fine operator from exactly the
    // same three diagonal inverses used in the correction below. Coarse
    // Galerkin hierarchy was built in the existing pressure-AMG setup.
    hxt5b::refresh_pc(PC,B,schurInv.p,schurInv.p+nv,schurInv.p+2*(std::size_t)nv);
  }
  void schur_velocity_project(const hxt5d::S22D4DOperator&op,Real*v){
    hxt5d::s22d4i_Q_apply(
      op.nfaces,op.faces,op.tvel,v,v+nv,v+2*(std::size_t)nv);
    hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(
      nv,op.xy,op.fixed,v);
  }
  // A residual-to-correction block Schur step, multiplicative AFTER Vanka.
  // K=[A,-BT;B,0], so q=rc-B*C*ru and du=C*(ru+BT*dp).
  void global_pressure_correction(const hxt5d::S22D4DOperator&op,
      hxt4a::BDevice<Real>&B,hxt4c::HybridAMG<Real>&PC,
      const Real*r,Real*out,int pin,int cycles,double damping){
    // C*r_u; global RHS from the exact monolithic B, not a separate FV flux.
    schur_scale<<<(3*nv+255)/256,256>>>(3*nv,schurInv.p,r,schurV.p);
    schur_velocity_project(op,schurV.p);
    hxt4a::B_apply(B,schurV.p,schurV.p+nv,
      schurV.p+2*(std::size_t)nv,schurBU.p);
    residual<<<(np+255)/256,256>>>(np,r+3*(std::size_t)nv,schurBU.p,schurRhs.p);
    hxt4a::pin_zero_kernel<Real><<<1,1>>>(pin,schurRhs.p);
    HXT1_CUDA(cudaMemset(schurDp.p,0,np*sizeof(Real)));
    // One or several cycles using the SAME Schur fine matrix as the AMG
    // preconditioner; never treat the V-cycle as an exact pressure solve.
    for(int i=0;i<cycles;++i){
      if(i){
        PC.fine.apply(schurDp.p,schurFineAx.p);
        residual<<<(np+255)/256,256>>>(np,schurRhs.p,
          schurFineAx.p,schurResidual.p);
      } else HXT1_CUDA(cudaMemcpy(schurResidual.p,schurRhs.p,
          np*sizeof(Real),cudaMemcpyDeviceToDevice));
      hxt4a::pin_zero_kernel<Real><<<1,1>>>(pin,schurResidual.p);
      PC.apply(schurResidual.p,schurStep.p);
      hxt4a::pin_zero_kernel<Real><<<1,1>>>(pin,schurStep.p);
      schur_add_inplace<<<(np+255)/256,256>>>(np,schurDp.p,schurStep.p,Real(1));
    }
    // Matching velocity correction C B^T dp, projected to the exact fixed
    // BF3 space. Must accompany the pressure update; not pressure alone.
    hxt4a::BT_apply(B,schurDp.p,schurBt.p,schurBt.p+nv,
      schurBt.p+2*(std::size_t)nv);
    schur_scale<<<(3*nv+255)/256,256>>>(3*nv,schurInv.p,schurBt.p,schurBt.p);
    schur_velocity_project(op,schurBt.p);
    schur_add_inplace<<<(3*nv+255)/256,256>>>(3*nv,
      schurBt.p,schurV.p,Real(1));
    schur_add_inplace<<<(3*nv+255)/256,256>>>(3*nv,out,schurBt.p,(Real)damping);
    schur_add_inplace<<<(np+255)/256,256>>>(np,out+3*(std::size_t)nv,
      schurDp.p,(Real)damping);
    schur_velocity_project(op,out);
    pressure_pin<<<1,1>>>(nv,pin,out);
    HXT1_CUDA(cudaGetLastError());
  }
  void prepare_color_bt(hxt4a::BDevice<Real>&B){
    if(colorBTRow.n)return;
    std::vector<std::int64_t> row((std::size_t)np+1),off((std::size_t)nv+1,0);
    std::vector<std::int32_t> col(B.col.n);
    HXT1_CUDA(cudaMemcpy(row.data(),B.row.p,row.size()*sizeof(row[0]),cudaMemcpyDeviceToHost));
    HXT1_CUDA(cudaMemcpy(col.data(),B.col.p,col.size()*sizeof(col[0]),cudaMemcpyDeviceToHost));
    if(row.front()!=0||row.back()!=(std::int64_t)col.size())throw std::runtime_error("bad B CSR for Vanka coloring");
    for(int c=0;c<np;++c)if(row[c+1]<row[c])throw std::runtime_error("bad B row ordering");
    for(int i:col){if(i<0||i>=nv)throw std::runtime_error("bad B column");++off[i+1];}
    for(int i=0;i<nv;++i)off[i+1]+=off[i];
    auto next=off;std::vector<std::int64_t> slots(col.size());std::vector<int> cells(col.size());
    for(int c=0;c<np;++c)for(auto q=row[c];q<row[c+1];++q){
      const auto j=next[col[q]]++;slots[j]=q;cells[j]=c;}
    colorBTRow.upload(off);colorBTSlot.upload(slots);colorBTCell.upload(cells);
    std::printf("NODALS_GPU_VANKA_COLOR_BT entries=%zu storageMiB=%.3f status=PASS\n",col.size(),
      (off.size()*sizeof(off[0])+slots.size()*sizeof(slots[0])+cells.size()*sizeof(cells[0]))/1048576.);
  }
  void restricted_color_residual(const hxt5d::S22D4DOperator&op,hxt4a::BDevice<Real>&B,
      const Real*k,const nodals_hxt1::TetVel*tv,int pin,const Real*r,const Real*out,
      const int*ids,int count){
    const int nrow=ids?8*count:nv;
    const int npRow=ids?count:np;
    color_velocity_residual<<<(nrow+127)/128,128>>>(ids?count:nv,nv,op.A.nnz,ids,tv,
      op.A.row.p,op.A.col.p,k,colorBTRow.p,colorBTSlot.p,colorBTCell.p,B.bx.p,B.by.p,B.bz.p,
      op.xy,op.fixed,r,out,vankaR.p);
    color_pressure_residual<<<(npRow+127)/128,128>>>(npRow,nv,pin,ids,B.row.p,B.col.p,
      B.bx.p,B.by.p,B.bz.p,r,out,vankaR.p);
    HXT1_CUDA(cudaGetLastError());
  }
  void precondition(const hxt5d::S22D4DOperator&op,hxt4a::BDevice<Real>&B,
      const Real*k,const nodals_hxt1::TetVel*tv,int pin,
      const Real*r,Real*out,int sweeps,double omega,
      hxt4c::HybridAMG<Real>*pressurePC,int schurCycles,double schurOmega){
    HXT1_CUDA(cudaMemset(out,0,n*sizeof(Real)));
    if(sweepMode){
      const int nc=(int)colorOffsets.size()-1;
      HXT1_CUDA(cudaMemset(bad.p,0,sizeof(unsigned long long)));
      const bool restricted=!structured;
      if(restricted)prepare_color_bt(B);
      bool first=true;
      for(int pass=0;pass<sweeps;++pass){
        const int directions=(sweepMode==2)?2:1;
        for(int dir=0;dir<directions;++dir)for(int j=0;j<nc;++j){
          const int col=dir?(nc-1-j):j;
          const int count=colorOffsets[col+1]-colorOffsets[col];
          const int* ids=colorCells.p+colorOffsets[col];
          if(first){HXT1_CUDA(cudaMemcpy(vankaR.p,r,n*sizeof(Real),cudaMemcpyDeviceToDevice));first=false;}
          else if(restricted){
            if(!colorResidualAudited){
              // One real GPU parity test on a nonzero correction. Fail closed
              // if the restricted action disagrees with the true monolithic one.
              restricted_color_residual(op,B,k,tv,pin,r,out,nullptr,0);
              apply(op,B,k,pin,out,vankaAz.p);
              residual<<<(n+255)/256,256>>>(n,r,vankaAz.p,vankaDelta.p);
              const double scale=std::max(1.e-300,std::max(red.norm(r),red.norm(vankaAz.p)));
              residual<<<(n+255)/256,256>>>(n,vankaDelta.p,vankaR.p,vankaAz.p);
              const double rel=red.norm(vankaAz.p)/scale;
              std::printf("NODALS_GPU_VANKA_COLOR_RESIDUAL_AUDIT relative=%.12e tol=1e-10 status=%s\n",rel,
                std::isfinite(rel)&&rel<=1.e-10?"PASS":"FAIL");
              if(!std::isfinite(rel)||rel>1.e-10)throw std::runtime_error("restricted color residual parity failure");
              colorResidualAudited=true;
            }else restricted_color_residual(op,B,k,tv,pin,r,out,ids,count);
          }else{apply(op,B,k,pin,out,vankaAz.p);
            residual<<<(n+255)/256,256>>>(n,r,vankaAz.p,vankaR.p);}
          if(mode==4){
            patch_apply_matrixfree_fp32<<<(count+63)/64,64>>>(count,nv,pin,op.A.nnz,
              tv,op.A.tetSlot.p,k,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
              op.xy,op.fixed,mfFaceByBubble,op.faces,localIts,localRestart,
              vankaR.p,out,bad.p,structured?op.v0:nullptr,structured?op.v1:nullptr,
              structured?op.v2:nullptr,structured?structured->lookup.p:nullptr,
              structured?structured->delta.p:nullptr,structured?structured->active:0,ids,omega);
          }else if(mode==0){
            if(fp32Active)patch_apply<float><<<(count+127)/128,128>>>(count,nv,pin,tv,B.row.p,B.col.p,
              B.bx.p,B.by.p,B.bz.p,patchLU32.p,piv.p,patchAinvB.p,patchSchur.p,
              op.xy,op.fixed,vankaR.p,out,bad.p,ids,omega);
            else patch_apply<Real><<<(count+127)/128,128>>>(count,nv,pin,tv,B.row.p,B.col.p,
              B.bx.p,B.by.p,B.bz.p,patchLU.p,piv.p,patchAinvB.p,patchSchur.p,
              op.xy,op.fixed,vankaR.p,out,bad.p,ids,omega);
          }else{
            if(fp32Active)patch_apply_coupled<float><<<(count+63)/64,64>>>(count,nv,pin,tv,
              op.xy,op.fixed,patchLU32.p,piv.p,mode,localIts,localRestart,vankaR.p,out,bad.p,ids,omega);
            else patch_apply_coupled<Real><<<(count+63)/64,64>>>(count,nv,pin,tv,
              op.xy,op.fixed,patchLU.p,piv.p,mode,localIts,localRestart,vankaR.p,out,bad.p,ids,omega);
          }
          // All other DOFs already satisfy the constraints; pressure pin is
          // initialized to zero and explicitly excluded from patch updates.
          color_project<<<(8*count+127)/128,128>>>(count,nv,ids,tv,mfFaceByBubble,op.faces,
            op.xy,op.fixed,out);
          HXT1_CUDA(cudaGetLastError());
        }
      }
      unsigned long long errors=0;
      HXT1_CUDA(cudaMemcpy(&errors,bad.p,sizeof(errors),cudaMemcpyDeviceToHost));
      if(errors)throw std::runtime_error("GPU multicolor Vanka nonfinite patch correction");
    }else for(int pass=0;pass<sweeps;++pass){
      if(pass){apply(op,B,k,pin,out,vankaAz.p);
        residual<<<(n+255)/256,256>>>(n,r,vankaAz.p,vankaR.p);}
      else HXT1_CUDA(cudaMemcpy(vankaR.p,r,n*sizeof(Real),cudaMemcpyDeviceToDevice));
      HXT1_CUDA(cudaMemset(vankaDelta.p,0,n*sizeof(Real)));
      HXT1_CUDA(cudaMemset(bad.p,0,sizeof(unsigned long long)));
      if(mode==3){
        vertex_star_apply<<<(nstars+63)/64,64>>>(nstars,nv,
          starOffsets.p,starDofs.p,starMatrixOffsets.p,starLU.p,starPivot.p,
          op.xy,op.fixed,vankaR.p,vankaDelta.p,bad.p);
      }else if(mode==4){
        patch_apply_matrixfree_fp32<<<(ntet+63)/64,64>>>(ntet,nv,pin,op.A.nnz,
          tv,op.A.tetSlot.p,k,B.row.p,B.col.p,B.bx.p,B.by.p,B.bz.p,
          op.xy,op.fixed,mfFaceByBubble,op.faces,localIts,localRestart,
          vankaR.p,vankaDelta.p,bad.p,
          structured?op.v0:nullptr,structured?op.v1:nullptr,structured?op.v2:nullptr,
          structured?structured->lookup.p:nullptr,
          structured?structured->delta.p:nullptr,structured?structured->active:0,nullptr,1.0);
      }else if(mode==0){
        if(fp32Active)patch_apply<float><<<(ntet+127)/128,128>>>(ntet,nv,pin,tv,B.row.p,B.col.p,
          B.bx.p,B.by.p,B.bz.p,patchLU32.p,piv.p,patchAinvB.p,patchSchur.p,
          op.xy,op.fixed,vankaR.p,vankaDelta.p,bad.p,nullptr,1.0);
        else patch_apply<Real><<<(ntet+127)/128,128>>>(ntet,nv,pin,tv,B.row.p,B.col.p,
          B.bx.p,B.by.p,B.bz.p,patchLU.p,piv.p,patchAinvB.p,patchSchur.p,
          op.xy,op.fixed,vankaR.p,vankaDelta.p,bad.p,nullptr,1.0);
      }else{
        if(fp32Active)patch_apply_coupled<float><<<(ntet+63)/64,64>>>(ntet,nv,pin,tv,
          op.xy,op.fixed,patchLU32.p,piv.p,mode,localIts,localRestart,
          vankaR.p,vankaDelta.p,bad.p,nullptr,1.0);
        else patch_apply_coupled<Real><<<(ntet+63)/64,64>>>(ntet,nv,pin,tv,
          op.xy,op.fixed,patchLU.p,piv.p,mode,localIts,localRestart,
          vankaR.p,vankaDelta.p,bad.p,nullptr,1.0);
      }
      weighted_velocity<<<(std::max(nv,np)+255)/256,256>>>(nv,np,pin,
        cover.p,vankaDelta.p,out,omega);
      hxt5d::s22d4i_Q_apply(
        op.nfaces,op.faces,op.tvel,out,out+nv,out+2*(std::size_t)nv);
      hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(nv,op.xy,op.fixed,out);
      pressure_pin<<<1,1>>>(nv,pin,out);
      HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
      unsigned long long errors=0;
      HXT1_CUDA(cudaMemcpy(&errors,bad.p,sizeof(errors),cudaMemcpyDeviceToHost));
      if(errors)throw std::runtime_error("GPU Vanka preconditioner nonfinite patch correction");
    }
    if(pressurePC){
      // Multiplicative: pressure Schur sees ONLY the residual left by Vanka.
      apply(op,B,k,pin,out,vankaAz.p);
      residual<<<(n+255)/256,256>>>(n,r,vankaAz.p,vankaR.p);
      global_pressure_correction(op,B,*pressurePC,vankaR.p,out,pin,
        schurCycles,schurOmega);
    }
  }
  SolveResult solve(const hxt5d::S22D4DOperator&op,hxt4a::BDevice<Real>&B,
      const nodals_hxt1::TetVel*tv,const Real*k,const int*faceByBubble,
      const Real*reducedMomentumRhs,const Real*continuitySource,
      Real*u0,Real*u1,Real*u2,Real*p,int pin,int maxIts,
      double rtol,double atol,int sweeps,double omega,int outer,
      bool continueOnRtolMiss,hxt4c::HybridAMG<Real>*pressurePC,
      int schurCycles,double schurOmega,bool correctionForm,
      const hxt5d::M3StructuredVector* compressed=nullptr){
    if(!(rtol>0.0&&rtol<1.0&&atol>=0.0&&sweeps>0&&omega>0&&omega<=1.0))
      throw std::runtime_error("GPU mono invalid tolerance/sweeps");
    if(mode==3 && !pressurePC)throw std::runtime_error("GPU vertex-star requires global pressure Schur");
    if(mode==4 && (!fp32Requested ||
        !(localIts==2 || localIts==5) || !(localRestart==2 || localRestart==5)))
      throw std::runtime_error("matrix-free Vanka requires fp32, local GMRES 2/5 iterations and restart 2/5");
    if(alGamma>0 && mode!=0 && mode!=3 && mode!=4)throw std::runtime_error("GPU AL supports block_lu, vertex_star or gmres_matrixfree only");
    if(pressurePC && (schurCycles<1 || !(schurOmega>0 && schurOmega<=1)))
      throw std::runtime_error("GPU Vanka-Schur invalid pressure correction cycles/damping");
    structured=compressed;
    if(structured && (mode!=4 || alGamma>0 || !op.bf3FluxMode || op.implicitDev || op.emacPicard))
      throw std::runtime_error("structured M3 unsupported monolithic configuration");
    const Real*activeK=augmented_matrix(op,B,tv,pin,k);
    if(alGamma>0 && ((mode==0||mode==4)?!alCsrAudited:outer==1))
      std::printf("NODALS_GPU_CELL_AL_OPERATOR mode=%s gamma=%.8e "
        "operator=%s rhs=BT_MPINV_G pinRow=EXCLUDED schurDiagonal=CONSISTENT csrMiB=%.3f status=EXPERIMENTAL\n",
        mode==0?"block_lu":(mode==4?"gmres_matrixfree":"vertex_star"),alGamma,
        (mode==0||mode==4)?"EXPLICIT_CSR_AUGMENTED":"MATRIXFREE_AUGMENTED",
        (double)alAugK.n*sizeof(Real)/1048576.);
    build(op,B,faceByBubble,tv,pin,activeK);
    if(pressurePC)prepare_global_schur(op,B,activeK,*pressurePC,pin);
    pack_old<<<(std::max(nv,np)+255)/256,256>>>(nv,np,u0,u1,u2,p,x.p);
    // Existing M3 uses reduced BF3 coordinates: make the same projection
    // BEFORE evaluating the initial coupled residual, not only after updates.
    hxt5d::s22d4i_Q_apply(
      op.nfaces,op.faces,op.tvel,x.p,x.p+nv,x.p+2*(std::size_t)nv);
    hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(nv,op.xy,op.fixed,x.p);
    pressure_pin<<<1,1>>>(nv,pin,x.p);
    if(alGamma>0 && (mode==0||mode==4) && !alCsrAudited){
      // Compare the augmented CSR with independently evaluated B and B^T.
      // The actual state can have near-zero divergence, so also use a
      // deterministic non-solenoidal probe, projected into the same space.
      auto auditAL = [&](const Real*probe,const char*name){
        hxt5d::m3_spmv<<<(nv+255)/256,256>>>(nv,op.A.nnz,
          op.A.row.p,op.A.col.p,activeK,probe,ax.p,op.xy,op.fixed);
        hxt5d::m3_spmv<<<(nv+255)/256,256>>>(nv,op.A.nnz,
          op.A.row.p,op.A.col.p,k,probe,vankaAz.p,op.xy,op.fixed);
        hxt4a::B_apply(B,probe,probe+nv,probe+2*(std::size_t)nv,alPressure.p);
        al_pressure_scale<<<(np+255)/256,256>>>(np,alInvVolume.p,alGamma,
          alPressure.p,alPressure.p,pin);
        hxt4a::BT_apply(B,alPressure.p,alBt.p,alBt.p+nv,alBt.p+2*(std::size_t)nv);
        hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(nv,op.xy,op.fixed,alBt.p);
        const double alNorm=redU.norm(alBt.p);
        const double baseNorm=redU.norm(vankaAz.p);
        schur_add_inplace<<<(3*nv+255)/256,256>>>(3*nv,vankaAz.p,alBt.p,Real(1));
        residual<<<(3*nv+255)/256,256>>>(3*nv,ax.p,vankaAz.p,krylov.r);
        HXT1_CUDA(cudaGetLastError());
        const double discrepancy=redU.norm(krylov.r);
        const double scale=std::max(1.e-300,std::max(redU.norm(ax.p),redU.norm(vankaAz.p)));
        const bool pass=std::isfinite(discrepancy)&&std::isfinite(scale)&&
          std::isfinite(alNorm)&&discrepancy/scale<1.e-8;
        std::printf("NODALS_GPU_AL_CSR_ACTION_AUDIT it=%d gamma=%.6e probe=%s diff=%.9e ref=%.9e rel=%.9e alNorm=%.9e baseNorm=%.9e status=%s\n",
          outer,alGamma,name,discrepancy,scale,discrepancy/scale,alNorm,baseNorm,pass?"PASS":"FAIL");
        if(!pass)throw std::runtime_error("AL assembled CSR does not match direct B^T M_p^-1 B action");
      };
      auditAL(x.p,"FLOW_STATE");
      std::vector<Real> probe(3*(std::size_t)nv);
      for(std::size_t j=0;j<probe.size();++j)
        probe[j]=(Real)((((j%101)*37)%101)/50.0-1.0);
      HXT1_CUDA(cudaMemcpy(xOld.p,probe.data(),probe.size()*sizeof(Real),cudaMemcpyHostToDevice));
      hxt5d::s22d4i_Q_apply(
        op.nfaces,op.faces,op.tvel,xOld.p,xOld.p+nv,xOld.p+2*(std::size_t)nv);
      hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(nv,op.xy,op.fixed,xOld.p);
      auditAL(xOld.p,"DETERMINISTIC");
      alCsrAudited=true;
    }
    hxt4a::BT_apply(B,p,bt.p,bt.p+nv,bt.p+2*(std::size_t)nv);
    rhs_velocity<<<(nv+255)/256,256>>>(nv,reducedMomentumRhs,
      bt.p,bt.p+nv,bt.p+2*(std::size_t)nv,b.p);
    rhs_pressure<<<(np+255)/256,256>>>(nv,np,pin,continuitySource,b.p);
    if(alGamma>0){
      // AL row operation: A_gamma=A+gamma B^T M_p^-1 B, and
      // f_gamma=f+gamma B^T M_p^-1 g, g = b_pressure.
      al_pressure_scale<<<(np+255)/256,256>>>(np,alInvVolume.p,alGamma,
        b.p+3*(std::size_t)nv,alPressure.p,pin);
      hxt4a::BT_apply(B,alPressure.p,alBt.p,alBt.p+nv,alBt.p+2*(std::size_t)nv);
      if(mode==0||mode==4){
        // The explicitly augmented M3 CSR is subject to exactly this row mask
        // inside m3_spmv; do not apply an extra Q projection to its RHS.
        hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(nv,op.xy,op.fixed,alBt.p);
      }else schur_velocity_project(op,alBt.p);
      schur_add_inplace<<<(3*nv+255)/256,256>>>(3*nv,b.p,alBt.p,Real(1));
    }
    // Experimental correction form: K delta = b - K x_old, delta_0=0.
    // b is the exact *existing* assembled monolithic RHS (including AL).
    // x_old is the REDUCED BF3 coordinate vector, pressure pin already fixed.
    // This is algebraically equivalent to the unchanged full-state solve.
    if(correctionForm){
      HXT1_CUDA(cudaMemcpy(xOld.p,x.p,n*sizeof(Real),cudaMemcpyDeviceToDevice));
      apply(op,B,activeK,pin,xOld.p,ax.p);
      residual<<<(n+255)/256,256>>>(n,b.p,ax.p,b.p);
      HXT1_CUDA(cudaMemset(x.p,0,n*sizeof(Real)));
      HXT1_CUDA(cudaGetLastError());
      if(outer==1)std::printf("NODALS_GPU_MONO_LINEAR_FORM=CORRECTION delta0=ZERO "
        "linearRhs=b_MINUS_K_xold weighting=NONE normalization=RHS "
        "scalars=SEGREGATED status=EXPERIMENTAL\n");
    }else if(outer==1)std::printf("NODALS_GPU_MONO_LINEAR_FORM=FULL_STATE "
        "weighting=NONE normalization=INITIAL_RESIDUAL scalars=SEGREGATED status=BASELINE\n");
    HXT1_CUDA(cudaMemcpy(src.p,continuitySource,np*sizeof(Real),cudaMemcpyDeviceToDevice));
    // Norm of pre-solve continuity, independent of arbitrary pressure gauge.
    hxt4a::B_apply(B,u0,u1,u2,vankaR.p+3*(std::size_t)nv);
    hxt5b::addsrc<<<(np+255)/256,256>>>(np,src.p,vankaR.p+3*(std::size_t)nv);
    hxt4a::pin_zero_kernel<Real><<<1,1>>>(pin,vankaR.p+3*(std::size_t)nv);
    SolveResult R;R.initialContinuity=redP.norm(vankaR.p+3*(std::size_t)nv);
    R.initial=true_residual(op,B,activeK,pin);R.final=R.initial;
    R.initialVelocity=redU.norm(krylov.r);
    // r_u(original) = r_u(AL) - gamma B^T M_p^-1 r_c.
    // Read-only diagnostic on the current coupled residual; scratch only.
    auto originalMomentumNorm = [&](){
      al_pressure_scale<<<(np+255)/256,256>>>(np,alInvVolume.p,alGamma,
        krylov.r+3*(std::size_t)nv,alPressure.p,pin);
      hxt4a::BT_apply(B,alPressure.p,alBt.p,alBt.p+nv,alBt.p+2*(std::size_t)nv);
      hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(nv,op.xy,op.fixed,alBt.p);
      residual<<<(3*nv+255)/256,256>>>(3*nv,krylov.r,alBt.p,vankaAz.p);
      HXT1_CUDA(cudaGetLastError());
      return redU.norm(vankaAz.p);
    };
    const bool auditOriginal=alGamma>0 && mode==4;
    const double originalInitial=auditOriginal?originalMomentumNorm():R.initialVelocity;
    const double target=std::max(atol,rtol*R.initial);
    if(!std::isfinite(R.initial))throw std::runtime_error("GPU monolithic initial residual nonfinite");
    while(R.its<maxIts && R.final>target){
      ++R.cycles;
      const double beta=true_residual(op,B,activeK,pin);
      hxt5e::copy_scaled_kernel<<<(n+255)/256,256>>>(n,krylov.r,krylov.v(0),(Real)(1./beta));
      std::vector<double> H((std::size_t)(restart+1)*restart,0.0),
        cs(restart,0.0),sn(restart,0.0),g(restart+1,0.0);g[0]=beta;
      auto h=[&](int i,int j)->double&{return H[(std::size_t)i*restart+j];};
      int steps=0;
      for(int j=0;j<restart && R.its<maxIts;++j){
        precondition(op,B,activeK,tv,pin,krylov.v(j),krylov.z(j),sweeps,omega,
          pressurePC,schurCycles,schurOmega);
        apply(op,B,activeK,pin,krylov.z(j),krylov.w);
        // Twice-reorthogonalized Arnoldi is cheap at the intended small restart.
        for(int rep=0;rep<2;++rep)for(int i=0;i<=j;++i){
          const double a=red.dot(krylov.w,krylov.v(i));h(i,j)+=a;
          hxt5e::axpy_kernel<<<(n+255)/256,256>>>(n,(Real)-a,krylov.v(i),krylov.w);
        }
        const double hn=red.norm(krylov.w);h(j+1,j)=hn;
        if(!std::isfinite(hn))throw std::runtime_error("GPU monolithic Arnoldi nonfinite");
        if(hn>1.e-30)hxt5e::copy_scaled_kernel<<<(n+255)/256,256>>>(
          n,krylov.w,krylov.v(j+1),(Real)(1.0/hn));
        for(int i=0;i<j;++i){const double a=h(i,j),bb=h(i+1,j);
          h(i,j)=cs[i]*a+sn[i]*bb;h(i+1,j)=-sn[i]*a+cs[i]*bb;}
        const double a=h(j,j),bb=h(j+1,j),rho=std::hypot(a,bb);
        cs[j]=rho>0?a/rho:1;sn[j]=rho>0?bb/rho:0;
        h(j,j)=rho;h(j+1,j)=0;
        g[j+1]=-sn[j]*g[j];g[j]=cs[j]*g[j];
        ++R.its;steps=j+1;
        if(std::fabs(g[j+1])<=target || hn<1.e-30)break;
      }
      if(!steps)break;
      std::vector<double> y(steps,0.0);
      for(int i=steps-1;i>=0;--i){double v=g[i];
        for(int j=i+1;j<steps;++j)v-=h(i,j)*y[j];
        if(!std::isfinite(v)||std::abs(h(i,i))<1.e-30)
          throw std::runtime_error("GPU monolithic singular Arnoldi triangular system");
        y[i]=v/h(i,i);
      }
      for(int j=0;j<steps;++j)
        hxt5e::axpy_kernel<<<(n+255)/256,256>>>(n,(Real)y[j],krylov.z(j),x.p);
      hxt5d::s22d4i_Q_apply(
        op.nfaces,op.faces,op.tvel,x.p,x.p+nv,x.p+2*(std::size_t)nv);
      hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(nv,op.xy,op.fixed,x.p);
      pressure_pin<<<1,1>>>(nv,pin,x.p);
      R.final=true_residual(op,B,activeK,pin);
      if(!std::isfinite(R.final))throw std::runtime_error("GPU mono nonfinite true residual");
    }
    R.final=true_residual(op,B,activeK,pin);
    R.rel=R.final/std::max(R.initial,1.e-300);R.ok=(R.final<=target);
    R.finalContinuity=redP.norm(krylov.r+3*(std::size_t)nv);
    R.finalVelocity=redU.norm(krylov.r);
    if(auditOriginal){
      const double originalFinal=originalMomentumNorm();
      std::printf("NODALS_GPU_AL_ORIGINAL_MOMENTUM it=%d gamma=%.9e initial=%.12e final=%.12e rel=%.12e augmentedFinal=%.12e contFinal=%.12e\n",
        outer,alGamma,originalInitial,originalFinal,originalFinal/std::max(originalInitial,1.e-300),
        R.finalVelocity,R.finalContinuity);
      if(!std::isfinite(originalInitial)||!std::isfinite(originalFinal))
        throw std::runtime_error("AL original momentum residual is nonfinite");
    }
    if(!R.ok){
      std::printf("NODALS_GPU_MONO_VANKA_INEXACT it=%d FGMRES=%d cycles=%d globalRel=%.12e "
        "initial=%.12e final=%.12e momAbs=%.12e contAbs=%.12e "
        "rtol=%.3e atol=%.3e accepted=%d status=%s\n",
        outer,R.its,R.cycles,R.rel,R.initial,R.final,R.finalVelocity,R.finalContinuity,
        rtol,atol,(int)continueOnRtolMiss,
        continueOnRtolMiss?"INEXACT_ACCEPTED":"FAIL");
      if(!continueOnRtolMiss)
        throw std::runtime_error("GPU mono FGMRES failed rtol: it="+std::to_string(outer)+
          " rel="+std::to_string(R.rel)+" target="+std::to_string(rtol));
      // Keep R.ok=false as a truthful convergence diagnostic. The caller
      // explicitly accepts a FINITE inexact iterate when configured.
    }
    // Reassemble full reduced-coordinate state before mapping to physical BF3.
    if(correctionForm){
      schur_add_inplace<<<(n+255)/256,256>>>(n,x.p,xOld.p,Real(1));
      hxt5d::s22d4i_Q_apply(
        op.nfaces,op.faces,op.tvel,x.p,x.p+nv,x.p+2*(std::size_t)nv);
      hxt5d::s22d4d_zero_fixed<<<(3*nv+255)/256,256>>>(
        nv,op.xy,op.fixed,x.p);
      pressure_pin<<<1,1>>>(nv,pin,x.p);
      HXT1_CUDA(cudaGetLastError());
    }
    // Map reduced BF3 coordinates to physical coefficients: T * u.
    hxt5d::s22d4i_T_apply(
      op.nfaces,op.faces,op.tvel,x.p,x.p+nv,x.p+2*(std::size_t)nv);
    unpack_new<<<(std::max(nv,np)+255)/256,256>>>(nv,np,x.p,u0,u1,u2,p,pin);
    HXT1_CUDA(cudaGetLastError());
    std::printf("NODALS_GPU_MONO_VANKA it=%d FGMRES=%d cycles=%d initial=%.12e final=%.12e "
      "rel=%.12e momInitial=%.12e momFinal=%.12e contInitial=%.12e contFinal=%.12e "
      "rtol=%.3e atol=%.3e local=%s localIts=%d localRestart=%d restart=%d vanka=%d omega=%.3f "
      "AMG=%s schurCycles=%d schurOmega=%.3f kOmega=UNMODIFIED status=%s\n",outer,R.its,R.cycles,
      R.initial,R.final,R.rel,R.initialVelocity,R.finalVelocity,
      R.initialContinuity,R.finalContinuity,rtol,atol,
      (mode==0?"block_lu":(mode==1?"full_lu":(mode==2?"gmres":(mode==4?"gmres_matrixfree":"vertex_star")))),localIts,localRestart,restart,sweeps,omega,
      pressurePC?"GLOBAL_PRESSURE_SCHUR":"NOT_USED",schurCycles,schurOmega,
      R.ok?"PASS":"INEXACT_ACCEPTED");
    return R;
  }
};
} // namespace nodals_gpu_mono
