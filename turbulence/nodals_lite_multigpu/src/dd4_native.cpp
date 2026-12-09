// Resident distributed FP64 Jacobi BiCGStab. Each rank owns rows; remote
// columns are read only. Host coordinates compact halo exchanges and reductions.
#include "simple_native.hpp"
#ifdef __CUDACC__
#define K4 __global__
#define L4(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define R4(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
#else
#define K4 inline
#define L4(n) for(int i=0;i<(n);i++)
#define R4(k,n,...) k(n,__VA_ARGS__)
#endif
namespace dd4 {
using namespace smp;
K4 void gather(int n,const double*x,const int*ids,double*y){L4(n)y[i]=x[ids[i]];}
K4 void direction(int n,double*p,const double*r,const double*v,double beta,double omega){L4(n)p[i]=r[i]+beta*(p[i]-omega*v[i]);}
K4 void jac(int n,double*y,const double*x,const double*d){L4(n)y[i]=x[i]/d[i];}
inline void upload(double*d,const double*s,int n){if(!n)return;
#ifdef __CUDACC__
ck(cudaMemcpy(d,s,8ULL*n,cudaMemcpyHostToDevice));
#else
std::copy_n(s,n,d);
#endif
}
inline void download(const double*d,double*s,int n){if(!n)return;
#ifdef __CUDACC__
ck(cudaMemcpy(s,d,8ULL*n,cudaMemcpyDeviceToHost));
#else
std::copy_n(d,n,s);
#endif
}
struct Scalar {
 int n,h,ns; Mat<double>A; Buf<int>send;
 Buf<double>b,d,x,r,rhat,p,v,s,t,ph,sh,full,pack,sum;
 Scalar(Desc a,int ns_,const int*ids,const double*di,const double*rhs):n(a.n),h(a.m-a.n),ns(ns_),A(a),send(ns,ids),b(n,rhs),d(n,di),x(n),r(n),rhat(n),p(n),v(n),s(n),t(n),ph(n),sh(n),full(a.m),pack(ns),sum(1){if(n<=0||h<0)throw std::runtime_error("invalid DD4 shape");for(int i=0;i<n;i++)if(!std::isfinite(di[i])||fabs(di[i])<1e-300)throw std::runtime_error("invalid scalar diagonal");for(int i=0;i<ns;i++)if(ids[i]<0||ids[i]>=n)throw std::runtime_error("invalid send index");}
 double dot(const double*a,const double*c){return inner(n,a,c,sum);}
 void halo(const double*x,double*out){R4(gather,ns,x,send.p,pack.p);download(pack.p,out,ns);}
 void mv(const double*x,const double*in,double*y,double a=1.,double beta=0.){R4(assign<double>,n,full.p,x);upload(full.p+n,in,h);R4(smp::mv<double>,n,A.view(),full.p,y,a,beta);}
 void op(int mode,const double*in,double*out,double a,double c){switch(mode){
 case 0:x.set(in);p.set(nullptr);v.set(nullptr);halo(x.p,out);break;
 case 1:R4(assign<double>,n,r.p,b.p);mv(x.p,in,r.p,-1.,1.);R4(assign<double>,n,rhat.p,r.p);out[0]=dot(r.p,r.p);break;
 case 2:out[0]=dot(rhat.p,r.p);break;
 case 3:R4(direction,n,p.p,r.p,v.p,a,c);R4(jac,n,ph.p,p.p,d.p);halo(ph.p,out);break;
 case 4:mv(ph.p,in,v.p);out[0]=dot(rhat.p,v.p);break;
 case 5:R4(assign<double>,n,s.p,r.p);R4(axpy<double>,n,s.p,v.p,-a);R4(axpy<double>,n,x.p,ph.p,a);out[0]=dot(s.p,s.p);break;
 case 6:R4(jac,n,sh.p,s.p,d.p);halo(sh.p,out);break;
 case 7:mv(sh.p,in,t.p);out[0]=dot(t.p,t.p);out[1]=dot(t.p,s.p);break;
 case 8:R4(axpy<double>,n,x.p,sh.p,a);R4(assign<double>,n,r.p,s.p);R4(axpy<double>,n,r.p,t.p,-a);out[0]=dot(r.p,r.p);break;
 case 9:halo(x.p,out);break;
 case 10:R4(assign<double>,n,r.p,b.p);mv(x.p,in,r.p,-1.,1.);out[0]=dot(r.p,r.p);break;
 case 11:x.get(out);break;
 default:throw std::runtime_error("unknown DD4 operation");}sync();}
};
}
extern "C" int dd4_is_cuda(){
#ifdef __CUDACC__
return 1;
#else
return 0;
#endif
}
extern "C" void* dd4_create(smp::Desc a,int ns,const int*ids,const double*d,const double*b,char*msg,int cap){try{return new dd4::Scalar(a,ns,ids,d,b);}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return nullptr;}}
extern "C" int dd4_op(void*v,int mode,const double*in,double*out,double a,double c,char*msg,int cap){try{static_cast<dd4::Scalar*>(v)->op(mode,in,out,a,c);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" double dd4_bytes(){return smp::live_bytes;}
extern "C" void dd4_destroy(void*v){delete static_cast<dd4::Scalar*>(v);}
