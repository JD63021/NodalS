// Standalone scalar BiCGStab with fixed Jacobi or multicolor GS preconditioner.
// The same implementation is compiled with g++ for CPU verification or nvcc for GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <chrono>
#include <cstdint>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define K __global__
#define LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
#define RUN(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
#else
#define K static inline
#define LOOP(n) for(int i=0;i<(n);++i)
#define RUN(k,n,...) k(n,__VA_ARGS__)
#endif
static uint64_t live=0,peak=0;
template<class T> struct Buf {
 T* p=nullptr; int n;
 explicit Buf(int n_,const T* h=nullptr):n(n_){if(n<=0)return;
#ifdef __CUDACC__
 ck(cudaMalloc((void**)&p,size_t(n)*sizeof(T)));if(h)ck(cudaMemcpy(p,h,size_t(n)*sizeof(T),cudaMemcpyHostToDevice));else ck(cudaMemset(p,0,size_t(n)*sizeof(T)));
#else
 p=new T[n]();if(h)std::copy(h,h+n,p);
#endif
 live+=size_t(n)*sizeof(T);peak=std::max(peak,live);
 }
 Buf(const Buf&)=delete;Buf& operator=(const Buf&)=delete;
 ~Buf(){if(!p)return;
#ifdef __CUDACC__
 cudaFree(p);
#else
 delete[] p;
#endif
 live-=size_t(n)*sizeof(T);
 }
 void get(T* h){if(!n)return;
#ifdef __CUDACC__
 ck(cudaMemcpy(h,p,size_t(n)*sizeof(T),cudaMemcpyDeviceToHost));
#else
 std::copy(p,p+n,h);
#endif
 }
};
struct View{const int* r;const int* c;const double* a;};
K void zero(int n,double*x){LOOP(n)x[i]=0.;}
K void copyv(int n,double*x,const double*y){LOOP(n)x[i]=y[i];}
K void axpy(int n,double*x,const double*y,double a){LOOP(n)x[i]+=a*y[i];}
K void mv(int n,View A,const double*x,double*y,double a,double b){LOOP(n){double s=0.;for(int j=A.r[i];j<A.r[i+1];++j)s+=A.a[j]*x[A.c[j]];y[i]=a*s+(b==0.?0.:b*y[i]);}}
K void jac(int n,const double*d,const double*b,double*x){LOOP(n)x[i]=b[i]/d[i];}
K void gs(int n,View A,const int*ids,const double*d,const double*b,double*x){LOOP(n){int r=ids[i];double z=b[r];for(int j=A.r[r];j<A.r[r+1];++j)z-=A.a[j]*x[A.c[j]];x[r]+=z/d[r];}}
K void upd(int n,double*p,const double*r,const double*v,double beta,double omega){LOOP(n)p[i]=r[i]+beta*(p[i]-omega*v[i]);}
#ifdef __CUDACC__
K void dotk(int n,const double*a,const double*b,double*out){__shared__ double sh[128];double s=0.;LOOP(n)s+=a[i]*b[i];sh[threadIdx.x]=s;__syncthreads();for(int k=64;k>0;k/=2){if(threadIdx.x<k)sh[threadIdx.x]+=sh[threadIdx.x+k];__syncthreads();}if(threadIdx.x==0)atomicAdd(out,sh[0]);}
#else
K void dotk(int n,const double*a,const double*b,double*out){LOOP(n)*out+=a[i]*b[i];}
#endif
static double dot(int n,const double*a,const double*b,Buf<double>&s){RUN(zero,1,s.p);RUN(dotk,n,a,b,s.p);double z;s.get(&z);return z;}
static double norm(int n,const double*a,Buf<double>&s){return std::sqrt(dot(n,a,a,s));}
using Clock=std::chrono::steady_clock;
static double secs(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
extern "C" int thermal_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
extern "C" int thermal_bic(int n,int nnz,const int*rp,const int*ci,const double*av,const double*dv,const double*rhs,double*x,int nc,const int*off,const int*ids,int sweeps,int mode,double tol,int cap,int*its,double*rel,double*stats,char*msg,int mlen){
 try{
 if(n<1||nnz<1||tol<=0||cap<1||sweeps<1||mode<0||mode>1)throw std::runtime_error("invalid solver settings");
 for(int i=0;i<n;++i)if(!std::isfinite(dv[i])||dv[i]<=0.)throw std::runtime_error("nonpositive or nonfinite diagonal");
 if(mode&&(!nc||off[0]!=0||off[nc]!=n))throw std::runtime_error("bad coloring");
 live=peak=0;auto start=Clock::now();
 Buf<int> R(n+1,rp),C(nnz,ci),ID(mode?n:0,ids);Buf<double>Aval(nnz,av),D(n,dv),B(n,rhs),X(n,x),r(n),rh(n),p(n),v(n),s(n),t(n),ph(n),sh(n),sum(1);View A{R.p,C.p,Aval.p};
 auto prec=[&](const double*b,double*z){if(!mode){RUN(jac,n,D.p,b,z);return;}RUN(zero,n,z);for(int j=0;j<sweeps;++j){for(int c=0;c<nc;++c)RUN(gs,off[c+1]-off[c],A,ID.p+off[c],D.p,b,z);for(int c=nc-1;c>=0;--c)RUN(gs,off[c+1]-off[c],A,ID.p+off[c],D.p,b,z);}};
 stats[0]=secs(start);start=Clock::now();
 RUN(copyv,n,r.p,B.p);RUN(mv,n,A,X.p,r.p,-1.,1.);RUN(copyv,n,rh.p,r.p);double bn=norm(n,B.p,sum);if(bn==0.)bn=1.;double rho0=1.,alpha=1.,omega=1.;*its=0;*rel=norm(n,r.p,sum)/bn;
 int breakdown=0;
 while(*its<cap&&*rel>tol){double rho=dot(n,rh.p,r.p,sum);if(!std::isfinite(rho)||std::abs(rho)<1e-300){breakdown=1;break;}
  RUN(upd,n,p.p,r.p,v.p,(*its?rho/rho0*alpha/omega:0.),omega);prec(p.p,ph.p);RUN(mv,n,A,ph.p,v.p,1.,0.);double den=dot(n,rh.p,v.p,sum);if(!std::isfinite(den)||std::abs(den)<1e-300){breakdown=2;break;}alpha=rho/den;
  RUN(copyv,n,s.p,r.p);RUN(axpy,n,s.p,v.p,-alpha);RUN(axpy,n,X.p,ph.p,alpha);++*its;
  if(norm(n,s.p,sum)<=tol*bn)break;
  prec(s.p,sh.p);RUN(mv,n,A,sh.p,t.p,1.,0.);double tt=dot(n,t.p,t.p,sum);if(!std::isfinite(tt)||tt<1e-300){breakdown=3;break;}omega=dot(n,t.p,s.p,sum)/tt;if(!std::isfinite(omega)||std::abs(omega)<1e-300){breakdown=4;break;}
  RUN(axpy,n,X.p,sh.p,omega);RUN(copyv,n,r.p,s.p);RUN(axpy,n,r.p,t.p,-omega);*rel=norm(n,r.p,sum)/bn;rho0=rho;if(!std::isfinite(*rel)){breakdown=5;break;}
 }
 RUN(copyv,n,r.p,B.p);RUN(mv,n,A,X.p,r.p,-1.,1.);*rel=norm(n,r.p,sum)/bn;X.get(x);stats[1]=secs(start);stats[2]=double(peak);stats[3]=breakdown;
 if(!std::isfinite(*rel))throw std::runtime_error("nonfinite true residual");return 0;
 }catch(const std::exception&e){std::snprintf(msg,mlen,"%s",e.what());return 1;}
}
