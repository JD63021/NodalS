// FP64 right-preconditioned BiCGSTAB; fixed forward multicolour GS.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <stdexcept>
#include <limits>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define K __global__
#define LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define LAUNCH(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void cb(cublasStatus_t s){if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS operation failed");}
#else
#define K static inline
#define LOOP(n) for(int i=0;i<(n);++i)
#define LAUNCH(k,n,...) do{if((n)>0)k(n,__VA_ARGS__);}while(0)
#endif
namespace fg {
template<class T> struct B {
 T*p=nullptr;int n;
 explicit B(int n_,const T*src=nullptr):n(n_){if(!n)return;
#ifdef __CUDACC__
 ck(cudaMalloc((void**)&p,size_t(n)*sizeof(T)));try{if(src)ck(cudaMemcpy(p,src,size_t(n)*sizeof(T),cudaMemcpyHostToDevice));else ck(cudaMemset(p,0,size_t(n)*sizeof(T)));}catch(...){cudaFree(p);throw;}
#else
 p=new T[n]();if(src)std::copy(src,src+n,p);
#endif
 }
 B(const B&)=delete;B&operator=(const B&)=delete;
 ~B(){
#ifdef __CUDACC__
 if(p)cudaFree(p);
#else
 delete[]p;
#endif
 }
 void get(T*out){
#ifdef __CUDACC__
 ck(cudaMemcpy(out,p,size_t(n)*sizeof(T),cudaMemcpyDeviceToHost));
#else
 std::copy(p,p+n,out);
#endif
 }
};
struct Blas {
#ifdef __CUDACC__
 cublasHandle_t h;Blas(){cb(cublasCreate(&h));}~Blas(){cublasDestroy(h);}
#endif
 double dot(int n,const double*a,const double*b){double z=0;
#ifdef __CUDACC__
 cb(cublasDdot(h,n,a,1,b,1,&z));
#else
 for(int i=0;i<n;i++)z+=a[i]*b[i];
#endif
 return z;}
 double norm(int n,const double*a){
#ifdef __CUDACC__
 double z=0;cb(cublasDnrm2(h,n,a,1,&z));return z;
#else
 return std::sqrt(dot(n,a,a));
#endif
 }
};
K void zero(int n,double*x){LOOP(n)x[i]=0;}
K void copy(int n,double*x,const double*b){LOOP(n)x[i]=b[i];}
K void mv(int n,const int*rp,const int*ci,const double*a,const double*x,double*y,int residual){LOOP(n){double z=0;for(int j=rp[i];j<rp[i+1];++j)z+=a[j]*x[ci[j]];y[i]=residual?y[i]-z:z;}}
K void gs(int n,const int*ids,const int*rp,const int*ci,const double*a,const double*inv,const double*b,double*x){LOOP(n){int row=ids[i];double z=b[row];for(int j=rp[row];j<rp[row+1];++j)if(ci[j]!=row)z-=a[j]*x[ci[j]];x[row]=z*inv[row];}}
K void direction(int n,double*p,const double*r,const double*v,double beta,double omega){LOOP(n)p[i]=r[i]+beta*(p[i]-omega*v[i]);}
K void subtract(int n,double*s,const double*r,const double*v,double alpha){LOOP(n)s[i]=r[i]-alpha*v[i];}
K void update(int n,double*x,const double*y,double alpha){LOOP(n)x[i]+=alpha*y[i];}
struct Matrix {int n,nc;const int*off;B<int> rp,ci,ids;B<double>a,inv;
 Matrix(int n_,int nz,const int*r,const int*c,const double*v,const double*d,int nc_,const int*o,const int*i):n(n_),nc(nc_),off(o),rp(n+1,r),ci(nz,c),ids(n,i),a(nz,v),inv(n,d){}
 void product(const double*x,double*y,int residual=0){LAUNCH(mv,n,rp.p,ci.p,a.p,x,y,residual);}
 void pre(const double*b,double*x,int sweeps){LAUNCH(zero,n,x);for(int s=0;s<sweeps;++s)for(int c=0;c<nc;++c)LAUNCH(gs,off[c+1]-off[c],ids.p+off[c],rp.p,ci.p,a.p,inv.p,b,x);}
};
static void validate(int n,int nz,const int*rp,const int*ci,const double*a,const double*inv,int nc,const int*off,const int*ids,int sweeps){
 if(n<=0||nz<=0||nc<=0||off[0]!=0||off[nc]!=n||rp[0]!=0||rp[n]!=nz||sweeps<1||sweeps>8)throw std::runtime_error("invalid FGS dimensions");
 std::vector<int>col(n,-1);for(int c=0;c<nc;c++){if(off[c]>=off[c+1])throw std::runtime_error("empty FGS colour");for(int j=off[c];j<off[c+1];j++){int i=ids[j];if(i<0||i>=n||col[i]>=0)throw std::runtime_error("invalid FGS permutation");col[i]=c;}}
 for(int i=0;i<n;i++){if(rp[i]>rp[i+1]||rp[i]<0||rp[i+1]>nz||!std::isfinite(inv[i])||inv[i]<=0)throw std::runtime_error("invalid FGS diagonal/row");for(int j=rp[i];j<rp[i+1];j++){int k=ci[j];if(k<0||k>=n||!std::isfinite(a[j])||(k!=i&&col[i]==col[k]))throw std::runtime_error("invalid FGS graph/value");}}
}
}
// Host-side greedy colouring of a symmetric structural graph.
extern "C" int a4_fgs_color(int n,const int*rp,const int*ci,int*color){try{std::fill(color,color+n,-1);std::vector<int>mark(n,-1);int nc=0;for(int i=0;i<n;i++){for(int j=rp[i];j<rp[i+1];++j){int k=ci[j];if(k<0||k>=n)return -1;if(color[k]>=0)mark[color[k]]=i;}int c=0;while(c<nc&&mark[c]==i)++c;if(c==nc)++nc;color[i]=c;}for(int i=0;i<n;i++)for(int j=rp[i];j<rp[i+1];++j)if(ci[j]!=i&&color[ci[j]]==color[i])return -2;return nc;}catch(...){return -3;}}
extern "C" int a4_fgs_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
extern "C" int a4_fgs_apply(int n,int nz,const int*rp,const int*ci,const double*a,const double*inv,int nc,const int*off,const int*ids,int sweeps,const double*b,double*x,char*msg,int len){try{fg::validate(n,nz,rp,ci,a,inv,nc,off,ids,sweeps);fg::Matrix A(n,nz,rp,ci,a,inv,nc,off,ids);fg::B<double>B(n,b),X(n);A.pre(B.p,X.p,sweeps);X.get(x);return 0;}catch(const std::exception&e){snprintf(msg,len,"%s",e.what());return 1;}}
extern "C" int a4_fgs_bic(int n,int nz,const int*rp,const int*ci,const double*a,const double*inv,int nc,const int*off,const int*ids,int sweeps,const double*b,double*x,double tol,int cap,int*its,double*rel,int*breakdown,char*msg,int len){try{
 using namespace fg;validate(n,nz,rp,ci,a,inv,nc,off,ids,sweeps);if(!(tol>0&&tol<1&&cap>0))throw std::runtime_error("invalid scalar tolerance/cap");Matrix A(n,nz,rp,ci,a,inv,nc,off,ids);Blas bl;B<double>X(n,x),F(n,b),r(n),rh(n),p(n),v(n),s(n),t(n),ph(n),sh(n);
 LAUNCH(copy,n,r.p,F.p);A.product(X.p,r.p,1);LAUNCH(copy,n,rh.p,r.p);double bn=bl.norm(n,r.p),rho0=1,alpha=1,omega=1;*its=0;*rel=bn?1.:0.;*breakdown=0;
 if(!std::isfinite(bn))throw std::runtime_error("nonfinite initial residual");
 while(*its<cap&&*rel>tol){double rho=bl.dot(n,rh.p,r.p);if(!std::isfinite(rho)||std::abs(rho)<1e-300){*breakdown=1;break;}double beta=*its?rho/rho0*alpha/omega:0.;if(!std::isfinite(beta)){*breakdown=2;break;}LAUNCH(direction,n,p.p,r.p,v.p,beta,omega);A.pre(p.p,ph.p,sweeps);A.product(ph.p,v.p);double den=bl.dot(n,rh.p,v.p);if(!std::isfinite(den)||std::abs(den)<1e-300){*breakdown=3;break;}alpha=rho/den;LAUNCH(subtract,n,s.p,r.p,v.p,alpha);LAUNCH(update,n,X.p,ph.p,alpha);++*its;if(bl.norm(n,s.p)<=tol*bn)break;A.pre(s.p,sh.p,sweeps);A.product(sh.p,t.p);double tt=bl.dot(n,t.p,t.p);if(!std::isfinite(tt)||tt<1e-300){*breakdown=4;break;}omega=bl.dot(n,t.p,s.p)/tt;if(!std::isfinite(omega)||std::abs(omega)<1e-300){*breakdown=5;break;}LAUNCH(update,n,X.p,sh.p,omega);LAUNCH(subtract,n,r.p,s.p,t.p,omega);*rel=bl.norm(n,r.p)/bn;rho0=rho;if(!std::isfinite(*rel))throw std::runtime_error("nonfinite iterative residual");}
 LAUNCH(copy,n,r.p,F.p);A.product(X.p,r.p,1);*rel=bn?bl.norm(n,r.p)/bn:0.;X.get(x);if(!std::isfinite(*rel))throw std::runtime_error("nonfinite true residual");return 0;
 }catch(const std::exception&e){snprintf(msg,len,"%s",e.what());return 1;}}
