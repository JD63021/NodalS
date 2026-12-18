#pragma once
#include "tet_assembly.hpp"
#include <vector>
#include <memory>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <chrono>
#include <cstdint>
#ifdef __CUDACC__
#define K __global__
#define LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define RUN(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
inline void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline void sync(){ck(cudaDeviceSynchronize());}
#else
#define K inline
#define LOOP(n) for(int i=0;i<(n);i++)
#define RUN(k,n,...) k(n,__VA_ARGS__)
inline void sync(){}
#endif
namespace smp {
static std::uint64_t live_bytes=0,peak_bytes=0;
static double setup_seconds=0,solve_seconds=0;
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
inline void reset_profile(){peak_bytes=live_bytes;setup_seconds=solve_seconds=0;}
struct BorrowTag{};
template<class T> struct Buf{T*p=nullptr;int n;bool owned=true;Buf(int sz,T*device,BorrowTag):p(device),n(sz),owned(false){if(n&&!p)throw std::runtime_error("null borrowed buffer");}Buf(int sz,const T*src=nullptr):n(sz){if(!n)return;
#ifdef __CUDACC__
ck(cudaMalloc((void**)&p,size_t(n)*sizeof(T)));if(src)ck(cudaMemcpy(p,src,size_t(n)*sizeof(T),cudaMemcpyHostToDevice));else ck(cudaMemset(p,0,size_t(n)*sizeof(T)));
#else
p=new T[n]();if(src)std::copy(src,src+n,p);
#endif
live_bytes+=size_t(n)*sizeof(T);peak_bytes=std::max(peak_bytes,live_bytes);
}~Buf(){release();}
void release(){if(!owned){p=nullptr;n=0;return;}
live_bytes-=size_t(n)*sizeof(T);
#ifdef __CUDACC__
if(p)cudaFree(p);
#else
delete[]p;
#endif
p=nullptr;n=0;
}Buf(const Buf&)=delete;
Buf(Buf&&o) noexcept:p(o.p),n(o.n),owned(o.owned){o.p=nullptr;o.n=0;}
Buf& operator=(Buf&&o) noexcept{if(this!=&o){release();p=o.p;n=o.n;owned=o.owned;o.p=nullptr;o.n=0;}return *this;}
void set(const T*src){if(!n)return;
#ifdef __CUDACC__
if(src)ck(cudaMemcpy(p,src,size_t(n)*sizeof(T),cudaMemcpyHostToDevice));else ck(cudaMemset(p,0,size_t(n)*sizeof(T)));
#else
if(src)std::copy(src,src+n,p);else std::fill(p,p+n,T{});
#endif
}
void get(T*dest){if(!n)return;
#ifdef __CUDACC__
ck(cudaMemcpy(dest,p,size_t(n)*sizeof(T),cudaMemcpyDeviceToHost));
#else
std::copy(p,p+n,dest);
#endif
}};
struct Desc{int n,m,nnz;const int*r,*c;const double*v;};
struct FDesc{int n,m,nnz;const int*r,*c;const float*v;};
template<class T>struct View{int n;const int*r,*c;const T*v;};
template<class T>struct Mat{int n,m;Buf<int>r,c;Buf<T>v;template<class D>Mat(D d):n(d.n),m(d.m),r(n+1,d.r),c(d.nnz,d.c),v(d.nnz,d.v){}template<class D>Mat(D d,T*device):n(d.n),m(d.m),r(n+1,d.r),c(d.nnz,d.c),v(d.nnz,device,BorrowTag{}){}View<T> view(){return{n,r.p,c.p,v.p};}};
template<class T> K void mv(int n,View<T>a,const T*x,T*y,T alpha,T beta){LOOP(n){T s=0;for(int j=a.r[i];j<a.r[i+1];j++)s+=a.v[j]*x[a.c[j]];y[i]=alpha*s+(beta==T(0)?T(0):beta*y[i]);}}
template<class T> K void assign(int n,T*x,const T*y){LOOP(n)x[i]=y[i];}
template<class T> K void zero(int n,T*x){LOOP(n)x[i]=0;}
template<class T> K void axpy(int n,T*x,const T*y,T a){LOOP(n)x[i]+=a*y[i];}
K void convert_down(int n,float*x,const double*y,double s){LOOP(n)x[i]=float(y[i]*s);}
K void convert_up(int n,double*x,const float*y,double s){LOOP(n)x[i]=double(y[i])*s;}
K void gs(int n,View<double>A,const int*ids,int np,const double*inv,const double*diag,const double*b,double*x,double damp,int comp){LOOP(n){int j=ids[i];if(comp<0){double r[3]={},dx[3]={};for(int a=0;a<3;a++){int row=a*np+j;r[a]=b[row];for(int k=A.r[row];k<A.r[row+1];k++)r[a]-=A.v[k]*x[A.c[k]];}for(int a=0;a<3;a++)for(int c=0;c<3;c++)dx[a]+=inv[9*j+3*a+c]*r[c];for(int a=0;a<3;a++)x[a*np+j]+=damp*dx[a];}else{int row=comp*np+j;double r=b[row];for(int k=A.r[row];k<A.r[row+1];k++)r-=A.v[k]*x[A.c[k]];x[row]+=damp*r/diag[row];}}}
K void corr(int n,double*u,const double*t,const double*q,double a){LOOP(n){for(int j=0;j<3;j++){double v=0;for(int k=0;k<3;k++)v+=q[9*i+3*j+k]*t[k*n+i];u[j*n+i]-=a*v;}}}
K void update_p(int n,double*p,double*z,const double*r,double beta){LOOP(n){p[i]=z[i]+beta*p[i];}}
K void smooth(int n,float*x,const float*r,const float*d){LOOP(n)x[i]+=d[i]*r[i];}
K void coarse(int n,const float*L,const float*b,float*x){LOOP(n){float s=0;for(int j=0;j<n;j++)s+=L[i*n+j]*b[j];x[i]=s;}}
#ifdef __CUDACC__
K void dot_k(int n,const double*a,const double*b,double*out){__shared__ double sh[128];double s=0;LOOP(n)s+=a[i]*b[i];sh[threadIdx.x]=s;__syncthreads();for(int t=64;t;t/=2){if(threadIdx.x<t)sh[threadIdx.x]+=sh[threadIdx.x+t];__syncthreads();}if(!threadIdx.x)atomicAdd(out,sh[0]);}
#else
K void dot_k(int n,const double*a,const double*b,double*out){LOOP(n)*out+=a[i]*b[i];}
#endif
inline double inner(int n,const double*a,const double*b,Buf<double>&sum){RUN(zero<double>,1,sum.p);RUN(dot_k,n,a,b,sum.p);double d;sum.get(&d);return d;}
inline double norm(int n,const double*a,Buf<double>&s){return std::sqrt(inner(n,a,a,s));}
struct LevelDesc{FDesc A,P,R;const float*d,*coarse_inv;};
struct Level{Mat<float>A,P,R;Buf<float>d,L,b,x,r;Level(LevelDesc a):A(a.A),P(a.P),R(a.R),d(a.A.n,a.d),L(a.coarse_inv?a.A.n*a.A.n:0,a.coarse_inv),b(a.A.n),x(a.A.n),r(a.A.n){}};
struct AMG{std::vector<Level*>lv;AMG(const LevelDesc*d,int n){for(int i=0;i<n;i++)lv.push_back(new Level(d[i]));}~AMG(){for(auto p:lv)delete p;}void cycle(int j){auto &l=*lv[j];int n=l.A.n;if(j+1==(int)lv.size()){RUN(coarse,n,l.L.p,l.b.p,l.x.p);return;}RUN(zero<float>,n,l.x.p);for(int k=0;k<2;k++){RUN(assign<float>,n,l.r.p,l.b.p);RUN(mv<float>,n,l.A.view(),l.x.p,l.r.p,-1.f,1.f);RUN(smooth,n,l.x.p,l.r.p,l.d.p);}RUN(assign<float>,n,l.r.p,l.b.p);RUN(mv<float>,n,l.A.view(),l.x.p,l.r.p,-1.f,1.f);auto &c=*lv[j+1];RUN(mv<float>,c.A.n,l.R.view(),l.r.p,c.b.p,1.f,0.f);cycle(j+1);RUN(mv<float>,n,l.P.view(),c.x.p,l.x.p,1.f,1.f);for(int k=0;k<2;k++){RUN(assign<float>,n,l.r.p,l.b.p);RUN(mv<float>,n,l.A.view(),l.x.p,l.r.p,-1.f,1.f);RUN(smooth,n,l.x.p,l.r.p,l.d.p);}}void apply(const double*b,double*x,double scale){auto &l=*lv[0];RUN(convert_down,l.A.n,l.b.p,b,1./scale);cycle(0);RUN(convert_up,l.A.n,x,l.x.p,scale);}};
#include "pmis_session.inc"
struct Params{int mode,sweeps,cap,steps;double damp,alpha,ptol,mscale,cscale,tol;};
struct Result{double rm,rc,mrel,pr;int pcg,miss;};
// G4C1: bridge from host-reduced operators; numerical Schur and inverses remain local.
struct DeviceFlow {double *a,*d,*g,*c,*diag,*iv,*f,*h;int device,nv,np,az,dz,gz,cz;};
struct SchurInput { const double* H; const double* refS; const double* refInv; const int* cslots; int nc; const int* er; void (*prepare)(const SchurInput&,Mat<double>&,const Mat<double>&,const Mat<double>&,Buf<double>&,int,double*); };
inline double g4c_profile[8]={};

struct Perf4SimpleSpace {
 Mat<double>A,B,D,G,C,Bt,S;int nv,np,n;
 Buf<double>U,P,F,H,di,iv,b,rr,t,r,dp,z,q,ap,sum;Buf<int>id;
 Perf4SimpleSpace(const Desc*m,const int*ids,const double*diag,const double*inv,const double*f,const double*g,const double*u,const double*p):
 A(m[0]),B(m[1]),D(m[2]),G(m[3]),C(m[4]),Bt(m[5]),S(m[6]),nv(A.n),np(C.n),n(nv/3),
 U(nv,u),P(np,p),F(nv,f),H(np,g),di(nv,diag),iv(18*n,inv),b(nv),rr(nv),t(nv),r(np),dp(np),z(np),q(np),ap(np),sum(1),id(n,ids){}
 void refresh(const Desc*m,const double*diag,const double*inv,const double*f,const double*g,const double*u,const double*p){
  Mat<double>* v[7]={&A,&B,&D,&G,&C,&Bt,&S};
  for(int j=0;j<7;j++){if(m[j].n!=v[j]->n||m[j].m!=v[j]->m||m[j].nnz!=v[j]->v.n)throw std::runtime_error("PERF4 SIMPLE fixed graph dimensions changed");if(j!=1&&j!=5)v[j]->v.set(m[j].v);}
  U.set(u);P.set(p);F.set(f);H.set(g);di.set(diag);iv.set(inv);
 }
};
static std::unique_ptr<Perf4SimpleSpace> perf4_simple_space;
static bool perf4_simple_enabled=false;
static bool perf5_prepared=false,perf5_skip_readback=false;

#include "perf6_trace.hpp"
inline void solve_perf4(const Desc*mat,const LevelDesc*ld,int levels,const int*off,int colors,const int*ids,const double*diag,const double*inv,const double*f,const double*g,double*u,double*p,Params par,Result*out,int*done,const SchurInput* input=nullptr,const DeviceFlow* dev=nullptr){reset_profile();std::fill_n(g4c_profile,8,0.);auto start=Clock::now();if(input||dev||levels!=0||par.mode||(!perf5_prepared&&(!diag||!inv||!f||!g)))throw std::runtime_error("PERF4 persistent SIMPLE requires full coupled PMIS path");
if(!perf5_prepared){if(!perf4_simple_space)perf4_simple_space=std::make_unique<Perf4SimpleSpace>(mat,ids,diag,inv,f,g,u,p);else perf4_simple_space->refresh(mat,diag,inv,f,g,u,p);}else if(!perf4_simple_space)throw std::runtime_error("PERF5 missing prepared SIMPLE workspace");
auto &w=*perf4_simple_space;auto&A=w.A;auto&B=w.B;auto&D=w.D;auto&G=w.G;auto&C=w.C;auto&Bt=w.Bt;auto&S=w.S;int nv=w.nv,np=w.np,n=w.n;auto&U=w.U;auto&P=w.P;auto&F=w.F;auto&H=w.H;auto&di=w.di;auto&iv=w.iv;std::unique_ptr<AMG> amg;
if(input)input->prepare(*input,S,C,B,iv,n,g4c_profile);
#ifdef SMP_PMIS
pmis_build_s=pmis_refresh_s=0;
if(levels==0){auto ts=Clock::now();if(!pmis_session||(pmis_interval>0&&pmis_session->updates+1>=pmis_interval)){pmis_session.reset();pmis_session=std::make_unique<PMISSession>();if(input||perf5_prepared){std::vector<double> hostS(S.v.n);S.v.get(hostS.data());Desc sd=mat[6];sd.v=hostS.data();g4c_profile[4]+=8.*S.v.n;pmis_session->build(sd,pmis_smoother,pmis_theta,pmis_pmax,pmis_terminal,pmis_omega,pmis_sweeps);}else pmis_session->build(mat[6],pmis_smoother,pmis_theta,pmis_pmax,pmis_terminal,pmis_omega,pmis_sweeps);sync();pmis_build_s=elapsed(ts);}else{if(input||perf5_prepared)pmis_session->refresh_device(mat[6],S.view(),pmis_refresh_fine,input&&input->refS!=nullptr,&g4c_profile[6]);else pmis_session->refresh(mat[6],pmis_refresh_fine);sync();pmis_refresh_s=elapsed(ts);}}
else {pmis_session.reset();amg=std::make_unique<AMG>(ld,levels);}
#else
if(levels==0)throw std::runtime_error("PMIS requires GPU build with imported NodalS source");amg=std::make_unique<AMG>(ld,levels);
#endif
auto&b=w.b;auto&rr=w.rr;auto&t=w.t;auto&r=w.r;auto&dp=w.dp;auto&z=w.z;auto&q=w.q;auto&ap=w.ap;auto&sum=w.sum;auto&id=w.id;
sync();setup_seconds=elapsed(start);
#ifdef SMP_PMIS
setup_seconds-=pmis_build_s+pmis_refresh_s;
#endif
start=Clock::now();*done=0;p6trace.begin();
for(int k=0;k<par.steps;k++){RUN(assign<double>,nv,b.p,F.p);RUN(mv<double>,nv,G.view(),P.p,b.p,-1.,1.);RUN(assign<double>,nv,rr.p,b.p);RUN(mv<double>,nv,A.view(),U.p,rr.p,-1.,1.);double r0=norm(nv,rr.p,sum);
p6trace.stamp(Perf6Trace::Predictor);
for(int a=par.mode?0:-1;a<(par.mode?3:0);a++)for(int s=0;s<par.sweeps;s++)for(int c=0;c<colors;c++)RUN(gs,off[c+1]-off[c],A.view(),id.p+off[c],n,iv.p,di.p,b.p,U.p,par.damp,a);
p6trace.stamp(Perf6Trace::Sweeps);
RUN(assign<double>,nv,rr.p,b.p);RUN(mv<double>,nv,A.view(),U.p,rr.p,-1.,1.);double mr=norm(nv,rr.p,sum)/std::max(r0,1e-30);
p6trace.stamp(Perf6Trace::Predictor);

RUN(mv<double>,np,D.view(),U.p,r.p,1.,0.);RUN(mv<double>,np,C.view(),P.p,r.p,-1.,1.);RUN(axpy<double>,np,r.p,H.p,-1.);double bn=norm(np,r.p,sum),rel=bn?1.:0.,rho0=0;RUN(zero<double>,np,dp.p);RUN(zero<double>,np,q.p);int it=0;
p6trace.stamp(Perf6Trace::PressureRhs);
while(it<par.cap&&rel>par.ptol){
#ifdef SMP_PMIS
if(levels==0)pmis_session->apply(r.p,z.p,bn);else
#endif
amg->apply(r.p,z.p,bn);
p6trace.stamp(Perf6Trace::VCycle);
double rho=inner(np,r.p,z.p,sum);
p6trace.stamp(Perf6Trace::PcgReductions);
if(!(rho>0&&std::isfinite(rho)))throw std::runtime_error("AMG-PCG nonpositive rho at SIMPLE iteration "+std::to_string(k+1)+" PCG iteration "+std::to_string(it+1));RUN(update_p,np,q.p,z.p,r.p,it?rho/rho0:0.);
p6trace.stamp(Perf6Trace::PcgVectors);
RUN(mv<double>,np,S.view(),q.p,ap.p,1.,0.);
p6trace.stamp(Perf6Trace::SchurMv);
double den=inner(np,q.p,ap.p,sum);
p6trace.stamp(Perf6Trace::PcgReductions);
if(!(den>0&&std::isfinite(den)))throw std::runtime_error("Schur nonpositive curvature");RUN(axpy<double>,np,dp.p,q.p,rho/den);RUN(axpy<double>,np,r.p,ap.p,-rho/den);rho0=rho;it++;
p6trace.stamp(Perf6Trace::PcgVectors);
rel=norm(np,r.p,sum)/bn;
p6trace.stamp(Perf6Trace::PcgReductions);
}
// True FP64 Schur residual before correction.
RUN(mv<double>,np,D.view(),U.p,r.p,1.,0.);RUN(mv<double>,np,C.view(),P.p,r.p,-1.,1.);RUN(axpy<double>,np,r.p,H.p,-1.);RUN(mv<double>,np,S.view(),dp.p,r.p,-1.,1.);rel=bn?norm(np,r.p,sum)/bn:0.;
p6trace.stamp(Perf6Trace::TruePressure);
RUN(mv<double>,nv,Bt.view(),dp.p,t.p,1.,0.);RUN(corr,n,U.p,t.p,iv.p+9*n,par.alpha);RUN(axpy<double>,np,P.p,dp.p,par.alpha);
p6trace.stamp(Perf6Trace::Correction);

RUN(assign<double>,nv,rr.p,F.p);RUN(mv<double>,nv,A.view(),U.p,rr.p,-1.,1.);RUN(mv<double>,nv,G.view(),P.p,rr.p,-1.,1.);double rm=norm(nv,rr.p,sum)/par.mscale;RUN(mv<double>,np,D.view(),U.p,r.p,1.,0.);RUN(mv<double>,np,C.view(),P.p,r.p,-1.,1.);RUN(axpy<double>,np,r.p,H.p,-1.);double rc=norm(np,r.p,sum)/par.cscale;
p6trace.stamp(Perf6Trace::FinalNorms);
if(!std::isfinite(rm+rc+rel))throw std::runtime_error("nonfinite SIMPLE residual");out[k]={rm,rc,mr,rel,it,rel>par.ptol};*done=k+1;if(std::max(rm,rc)<par.tol)break;}sync();solve_seconds=elapsed(start);if(!perf5_skip_readback){U.get(u);P.get(p);}}
inline void solve(const Desc*mat,const LevelDesc*ld,int levels,const int*off,int colors,const int*ids,const double*diag,const double*inv,const double*f,const double*g,double*u,double*p,Params par,Result*out,int*done,const SchurInput* input=nullptr,const DeviceFlow* dev=nullptr){if(perf4_simple_enabled){solve_perf4(mat,ld,levels,off,colors,ids,diag,inv,f,g,u,p,par,out,done,input,dev);return;}reset_profile();std::fill_n(g4c_profile,8,0.);auto start=Clock::now();Mat<double>A=dev?Mat<double>(mat[0],dev->a):Mat<double>(mat[0]);Mat<double>B(mat[1]);Mat<double>D=dev?Mat<double>(mat[2],dev->d):Mat<double>(mat[2]);Mat<double>G=dev?Mat<double>(mat[3],dev->g):Mat<double>(mat[3]);Mat<double>C=dev?Mat<double>(mat[4],dev->c):Mat<double>(mat[4]);Mat<double>Bt(mat[5]),S(mat[6]);int nv=A.n,np=C.n,n=nv/3;Buf<double>U(nv,u),P(np,p),F=dev?Buf<double>(nv,dev->f,BorrowTag{}):Buf<double>(nv,f),H=dev?Buf<double>(np,dev->h,BorrowTag{}):Buf<double>(np,g),di=dev?Buf<double>(nv,dev->diag,BorrowTag{}):Buf<double>(nv,diag),iv=dev?Buf<double>(18*n,dev->iv,BorrowTag{}):Buf<double>(18*n,inv);std::unique_ptr<AMG> amg;
if(input)input->prepare(*input,S,C,B,iv,n,g4c_profile);
#ifdef SMP_PMIS
pmis_build_s=pmis_refresh_s=0;
if(levels==0){auto ts=Clock::now();if(!pmis_session||(pmis_interval>0&&pmis_session->updates+1>=pmis_interval)){pmis_session.reset();pmis_session=std::make_unique<PMISSession>();if(input){std::vector<double> hostS(S.v.n);S.v.get(hostS.data());Desc sd=mat[6];sd.v=hostS.data();g4c_profile[4]+=8.*S.v.n;pmis_session->build(sd,pmis_smoother,pmis_theta,pmis_pmax,pmis_terminal,pmis_omega,pmis_sweeps);}else pmis_session->build(mat[6],pmis_smoother,pmis_theta,pmis_pmax,pmis_terminal,pmis_omega,pmis_sweeps);sync();pmis_build_s=elapsed(ts);}else{if(input)pmis_session->refresh_device(mat[6],S.view(),pmis_refresh_fine,input->refS!=nullptr,&g4c_profile[6]);else pmis_session->refresh(mat[6],pmis_refresh_fine);sync();pmis_refresh_s=elapsed(ts);}}
else {pmis_session.reset();amg=std::make_unique<AMG>(ld,levels);}
#else
if(levels==0)throw std::runtime_error("PMIS requires GPU build with imported NodalS source");amg=std::make_unique<AMG>(ld,levels);
#endif
Buf<double>b(nv),rr(nv),t(nv),r(np),dp(np),z(np),q(np),ap(np),sum(1);Buf<int>id(n,ids);
sync();setup_seconds=elapsed(start);
#ifdef SMP_PMIS
setup_seconds-=pmis_build_s+pmis_refresh_s;
#endif
start=Clock::now();*done=0;
for(int k=0;k<par.steps;k++){RUN(assign<double>,nv,b.p,F.p);RUN(mv<double>,nv,G.view(),P.p,b.p,-1.,1.);RUN(assign<double>,nv,rr.p,b.p);RUN(mv<double>,nv,A.view(),U.p,rr.p,-1.,1.);double r0=norm(nv,rr.p,sum);for(int a=par.mode?0:-1;a<(par.mode?3:0);a++)for(int s=0;s<par.sweeps;s++)for(int c=0;c<colors;c++)RUN(gs,off[c+1]-off[c],A.view(),id.p+off[c],n,iv.p,di.p,b.p,U.p,par.damp,a);RUN(assign<double>,nv,rr.p,b.p);RUN(mv<double>,nv,A.view(),U.p,rr.p,-1.,1.);double mr=norm(nv,rr.p,sum)/std::max(r0,1e-30);
RUN(mv<double>,np,D.view(),U.p,r.p,1.,0.);RUN(mv<double>,np,C.view(),P.p,r.p,-1.,1.);RUN(axpy<double>,np,r.p,H.p,-1.);double bn=norm(np,r.p,sum),rel=bn?1.:0.,rho0=0;RUN(zero<double>,np,dp.p);RUN(zero<double>,np,q.p);int it=0;while(it<par.cap&&rel>par.ptol){
#ifdef SMP_PMIS
if(levels==0)pmis_session->apply(r.p,z.p,bn);else
#endif
amg->apply(r.p,z.p,bn);double rho=inner(np,r.p,z.p,sum);if(!(rho>0&&std::isfinite(rho)))throw std::runtime_error("AMG-PCG nonpositive rho at SIMPLE iteration "+std::to_string(k+1)+" PCG iteration "+std::to_string(it+1));RUN(update_p,np,q.p,z.p,r.p,it?rho/rho0:0.);RUN(mv<double>,np,S.view(),q.p,ap.p,1.,0.);double den=inner(np,q.p,ap.p,sum);if(!(den>0&&std::isfinite(den)))throw std::runtime_error("Schur nonpositive curvature");RUN(axpy<double>,np,dp.p,q.p,rho/den);RUN(axpy<double>,np,r.p,ap.p,-rho/den);rho0=rho;it++;rel=norm(np,r.p,sum)/bn;}
// True FP64 Schur residual before correction.
RUN(mv<double>,np,D.view(),U.p,r.p,1.,0.);RUN(mv<double>,np,C.view(),P.p,r.p,-1.,1.);RUN(axpy<double>,np,r.p,H.p,-1.);RUN(mv<double>,np,S.view(),dp.p,r.p,-1.,1.);rel=bn?norm(np,r.p,sum)/bn:0.;RUN(mv<double>,nv,Bt.view(),dp.p,t.p,1.,0.);RUN(corr,n,U.p,t.p,iv.p+9*n,par.alpha);RUN(axpy<double>,np,P.p,dp.p,par.alpha);
RUN(assign<double>,nv,rr.p,F.p);RUN(mv<double>,nv,A.view(),U.p,rr.p,-1.,1.);RUN(mv<double>,nv,G.view(),P.p,rr.p,-1.,1.);double rm=norm(nv,rr.p,sum)/par.mscale;RUN(mv<double>,np,D.view(),U.p,r.p,1.,0.);RUN(mv<double>,np,C.view(),P.p,r.p,-1.,1.);RUN(axpy<double>,np,r.p,H.p,-1.);double rc=norm(np,r.p,sum)/par.cscale;if(!std::isfinite(rm+rc+rel))throw std::runtime_error("nonfinite SIMPLE residual");out[k]={rm,rc,mr,rel,it,rel>par.ptol};*done=k+1;if(std::max(rm,rc)<par.tol)break;}sync();solve_seconds=elapsed(start);U.get(u);P.get(p);}
}
#undef K
#undef LOOP
#undef RUN
