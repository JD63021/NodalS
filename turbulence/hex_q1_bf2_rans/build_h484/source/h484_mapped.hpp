#pragma once
// Archived Enayet P1 inlet on the physical y-z section, normalized to unit bulk.
// Read-only arrays in host memory and CUDA global memory; no request ABI change.
static const double h484_tri_host[6480]={
#include "h484_tri.inc"
};
#ifdef __CUDACC__
static __device__ const double h484_tri_device[6480]={
#include "h484_tri.inc"
};
#endif
static const int h484_off_host[1025]={
#include "h484_off.inc"
};
#ifdef __CUDACC__
static __device__ const int h484_off_device[1025]={
#include "h484_off.inc"
};
#endif
static const int h484_ids_host[5552]={
#include "h484_ids.inc"
};
#ifdef __CUDACC__
static __device__ const int h484_ids_device[5552]={
#include "h484_ids.inc"
};
#endif
HX_HD static inline double h484_mapped_value(double y,double z){
#ifdef __CUDA_ARCH__
 const double *t=h484_tri_device;const int *o=h484_off_device,*idx=h484_ids_device;
#else
 const double *t=h484_tri_host;const int *o=h484_off_host,*idx=h484_ids_host;
#endif
 int i=int((y+.5)*32),j=int((z+.5)*32);if(y<-.500000001||y>.500000001||z<-.500000001||z>.500000001)return NAN;
 i=i<0?0:(i>31?31:i);j=j<0?0:(j>31?31:j);int bin=32*j+i;
 for(int q=o[bin];q<o[bin+1];++q){const double *a=t+9*idx[q];double b0=a[0]*y+a[1]*z+a[2],b1=a[3]*y+a[4]*z+a[5];if(b0>=-1e-9&&b1>=-1e-9&&b0+b1<=1.+1e-9)return fmax(0.,a[6]*y+a[7]*z+a[8]);}
 return NAN; // never silently substitute another profile
}
