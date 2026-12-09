#ifdef SMP_PMIS
#include "pmis_adapter.hpp"
#endif
#include "simple_native.hpp"
namespace dd2 {
using namespace smp;
#ifdef __CUDACC__
#define DK __global__
#define DL(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
#define DR(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
#else
#define DK inline
#define DL(n) for(int i=0;i<n;i++)
#define DR(k,n,...) k(n,__VA_ARGS__)
#endif
DK void gather(int n,const double*x,const int*ids,double*y){DL(n)y[i]=x[ids[i]];}
DK void add_at(int n,double*x,const int*ids,const double*y){DL(n)x[ids[i]]+=y[i];}
DK void plus_constant(int n,double*x,double a){DL(n)x[i]+=a;}
DK void diag_apply(int n,const double*d,const double*r,double*z){DL(n)z[i]=d[i]*r[i];}
inline void copy(double* d,const double*s,int n){if(!n)return;
#ifdef __CUDACC__
ck(cudaMemcpy(d,s,8ULL*n,cudaMemcpyDeviceToDevice));
#else
std::copy_n(s,n,d);
#endif
}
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
struct Local {
 int n,h,o,ne,oe; Mat<double>A; Buf<int> sendq,sendr; Buf<double>b,x,r,q,z,ap,full,rr,zz,pack,ones,sum;
#ifdef SMP_PMIS
 PMISSession mg;
#else
 Buf<double>inv;
#endif
 Local(Desc a,Desc l,int nq,const int*iq,int nr,const int*ir):n(a.n),h(a.m-a.n),o(l.n-a.n),ne(nq),oe(nr),A(a),sendq(nq,iq),sendr(nr,ir),b(n),x(n),r(n),q(n),z(n),ap(n),full(a.m),rr(l.n),zz(l.n),pack(std::max(nq,nr)),ones(n),sum(1)
#ifndef SMP_PMIS
 ,inv(l.n)
#endif
 {if(n<=0||h<0||o<0||l.m!=l.n)throw std::runtime_error("invalid local shapes");std::vector<double> unit(n,1.);ones.set(unit.data());
#ifdef SMP_PMIS
 mg.build(l,2,.25,8,128,.7,1);
#else
 std::vector<double>d(l.n);for(int i=0;i<l.n;i++){double a=0;for(int j=l.r[i];j<l.r[i+1];j++)if(l.c[j]==i)a=l.v[j];if(!(a>0))throw std::runtime_error("nonpositive local diagonal");d[i]=1/a;}inv.set(d.data());
#endif
 }
 void export_indices(const double*v,Buf<int>&ids,double*out){DR(gather,ids.n,v,ids.p,pack.p);download(pack.p,out,ids.n);}
 double dot(const double*a,const double*c){return inner(n,a,c,sum);}
 // Every operation is synchronous at the host boundary. Only compact buffers or scalars cross it.
 void op(int mode,const double*in,double*out,double a,double c){switch(mode){
 case 0: b.set(in);copy(r.p,b.p,n);x.set(nullptr);q.set(nullptr);out[0]=dot(r.p,r.p);break;
 case 1: export_indices(r.p,sendr,out);out[oe]=dot(r.p,ones.p);break;
 case 2: copy(rr.p,r.p,n);upload(rr.p+n,in,o);
#ifdef SMP_PMIS
 mg.apply(rr.p,zz.p,1.);
#else
 DR(diag_apply,n+o,inv.p,rr.p,zz.p);
#endif
 copy(z.p,zz.p,n);DR(plus_constant,n,z.p,a);download(zz.p+n,out,o);break;
 case 3: upload(pack.p,in,oe);DR(add_at,oe,z.p,sendr.p,pack.p);out[0]=dot(r.p,z.p);break;
 case 4: DR(update_p,n,q.p,z.p,r.p,a);export_indices(q.p,sendq,out);break;
 case 5: copy(full.p,q.p,n);upload(full.p+n,in,h);DR(mv<double>,n,A.view(),full.p,ap.p,1.,0.);out[0]=dot(q.p,ap.p);break;
 case 6: DR(axpy<double>,n,x.p,q.p,a);DR(axpy<double>,n,r.p,ap.p,-a);out[0]=dot(r.p,r.p);break;
 case 7: export_indices(x.p,sendq,out);break;
 case 8: copy(full.p,x.p,n);upload(full.p+n,in,h);copy(ap.p,b.p,n);DR(mv<double>,n,A.view(),full.p,ap.p,-1.,1.);out[0]=dot(ap.p,ap.p);break;
 case 9: x.get(out);break;
 // Audit only: full local vectors through host, using exactly the same operators and AMG.
 case 10: full.set(in);DR(mv<double>,n,A.view(),full.p,ap.p,1.,0.);ap.get(out);break;
 case 11: rr.set(in);
#ifdef SMP_PMIS
 mg.apply(rr.p,zz.p,1.);
#else
 DR(diag_apply,n+o,inv.p,rr.p,zz.p);
#endif
 zz.get(out);break;
 case 12: z.get(out);break;
 case 13: ap.get(out);break;
 default:throw std::runtime_error("unknown DD2 op");}sync();}
 double bytes(){double v=live_bytes;
#ifdef SMP_PMIS
 v+=mg.bytes;
#endif
 return v;}
};
}
extern "C" void* dd2_create(smp::Desc a,smp::Desc l,int nq,const int*iq,int nr,const int*ir,char*msg,int cap){try{return new dd2::Local(a,l,nq,iq,nr,ir);}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return nullptr;}}
extern "C" int dd2_op(void*v,int mode,const double*in,double*out,double a,double b,char*msg,int cap){try{static_cast<dd2::Local*>(v)->op(mode,in,out,a,b);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" double dd2_bytes(void*v){return static_cast<dd2::Local*>(v)->bytes();}
extern "C" void dd2_destroy(void*v){delete static_cast<dd2::Local*>(v);}
