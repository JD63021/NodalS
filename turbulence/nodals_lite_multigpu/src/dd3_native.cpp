// DD3: local rectangular component-diagonal momentum operator. Owned rows first,
// peer columns last. No halo writes during a local colour sweep.
#include "simple_native.hpp"
#ifdef __CUDACC__
#define K __global__
#define LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define RUN(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
#else
#define K inline
#define LOOP(n) for(int i=0;i<(n);i++)
#define RUN(k,n,...) k(n,__VA_ARGS__)
#endif
namespace dd3 {
using namespace smp;
K void gather_m(int n,const double*x,const int*ids,double*y){LOOP(n)y[i]=x[ids[i]];}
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
struct Momentum {
 int n,h,ns,np; bool block; Mat<double>A; Buf<int>send,ids; std::vector<int>off;
 Buf<double>x,b,d,r,pack,sum;
 Momentum(Desc a,int nc,const int*o,const int*i,int ns_,const int*s,const double*di,const double*f,bool block_=false):n(a.n),h(a.m-a.n),ns(ns_),np(block_?a.n/3:a.n),block(block_),A(a),send(ns,s),ids(np,i),off(o,o+nc+1),x(a.m),b(n,f),d(block?9*np:n,di),r(n),pack(ns),sum(1){
 if(n<=0||h<0||nc<1||off.front()!=0||off.back()!=np||(block&&n%3!=0))throw std::runtime_error("invalid momentum layout");
 for(int j=0;j<(block?9*np:n);j++)if((!block&&!(di[j]>0))||!std::isfinite(di[j]))throw std::runtime_error("invalid momentum diagonal");}
 void export_halo(double*out){RUN(gather_m,ns,x.p,send.p,pack.p);download(pack.p,out,ns);}
 void op(int mode,const double*in,double*out,double damp){switch(mode){
 case 0:upload(x.p,in,n);export_halo(out);break;
 case 1:upload(x.p+n,in,h);for(size_t c=0;c+1<off.size();c++)RUN(gs,off[c+1]-off[c],A.view(),ids.p+off[c],np,block?d.p:(const double*)nullptr,d.p,b.p,x.p,damp,block?-1:0);export_halo(out);break;
 case 2:upload(x.p+n,in,h);RUN(assign<double>,n,r.p,b.p);RUN(mv<double>,n,A.view(),x.p,r.p,-1.,1.);out[0]=inner(n,r.p,r.p,sum);break;
 case 3:download(x.p,out,n);break;
 default:throw std::runtime_error("unknown momentum op");}sync();}
};
}
extern "C" int dd3_is_cuda(){
#ifdef __CUDACC__
return 1;
#else
return 0;
#endif
}
extern "C" void* dd3_create(smp::Desc a,int nc,const int*off,const int*ids,int ns,const int*send,const double*d,const double*b,char*msg,int cap){try{return new dd3::Momentum(a,nc,off,ids,ns,send,d,b);}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return nullptr;}}
extern "C" int dd3_op(void*v,int mode,const double*in,double*out,double damp,char*msg,int cap){try{static_cast<dd3::Momentum*>(v)->op(mode,in,out,damp);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" double dd3_bytes(){return smp::live_bytes;}
extern "C" void dd3_destroy(void*v){delete static_cast<dd3::Momentum*>(v);}

extern "C" void* dd3_create_block(smp::Desc a,int nc,const int*off,const int*ids,int ns,const int*send,const double*inv,const double*b,char*msg,int cap){try{return new dd3::Momentum(a,nc,off,ids,ns,send,inv,b,true);}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return nullptr;}}
