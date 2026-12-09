#pragma once
// Device-view operations; host bridges are explicitly transitional.
#include "simple_native.hpp"
namespace g4b {
#ifdef __CUDACC__
#define GB_K __global__
#define GB_LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define GB_RUN(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);::ck(cudaGetLastError());}}while(0)
__device__ inline double madd(double s,double a,double b){return __dadd_rn(s,__dmul_rn(a,b));}
#else
#define GB_K inline
#define GB_LOOP(n) for(int i=0;i<(n);++i)
#define GB_RUN(k,n,...) do{if((n)>0)k(n,__VA_ARGS__);}while(0)
inline double madd(double s,double a,double b){return s+a*b;}
#endif
GB_K void add_values(int n,double*dst,const double*src){GB_LOOP(n)dst[i]+=src[i];}
// r contains absolute CSR positions, col/val start at base. x is full.
GB_K void cross_action(int n,const int*r,const int*c,const double*v,int base,const double*x,double*f){GB_LOOP(n){double s=0;for(int j=r[i]-base;j<r[i+1]-base;++j)s=madd(s,v[j],x[c[j]]);f[i]-=s;}}
GB_K void reduce_values(int n,smp::View<double>A,const int*rows,const int*map,const int*rp,double*out,const double*bc,double*action,int*bad){GB_LOOP(n){int r=rows?rows[i]:i,q=rp[i],end=rp[i+1];double s=0;for(int k=A.r[r];k<A.r[r+1];++k){int j=A.c[k],c=map?map[j]:j;double v=A.v[k];if(bc)s=madd(s,v,bc[j]);if(c>=0){if(q<end)out[q]=v;++q;}}if(action)action[i]=s;if(q!=end){
#ifdef __CUDACC__
 atomicExch(bad,1);
#else
 *bad=1;
#endif
 }}}
inline void launch_reduce(int n,smp::View<double>A,const int*rows,const int*map,const int*rp,double*out,const double*bc,double*action,int*bad){GB_RUN(reduce_values,n,A,rows,map,rp,out,bc,action,bad);}
inline void launch_add(int n,double*dst,const double*src){GB_RUN(add_values,n,dst,src);}
inline void launch_cross(int n,const int*r,const int*c,const double*v,int base,const double*x,double*f){GB_RUN(cross_action,n,r,c,v,base,x,f);}
template<class T> inline void upload(T*dst,const T*src,int n){if(!n)return;
#ifdef __CUDACC__
 ::ck(cudaMemcpy(dst,src,size_t(n)*sizeof(T),cudaMemcpyHostToDevice));
#else
 std::copy_n(src,n,dst);
#endif
}
// stats: allocation, upload, kernel, download, H2D, D2H, tracked peak.
inline void reduce_bridge(smp::Desc a,int nr,const int*rows,const int*map,const int*rp,const double*bc,double*out,double*action,double*stats){
 if(nr<0||nr>a.n||rp[0]!=0||rp[nr]<0||rp[nr]>a.nnz)throw std::runtime_error("G4B invalid reduction dimensions");
 std::fill_n(stats,7,0.);smp::reset_profile();auto t=smp::Clock::now();
 smp::Buf<int> ar(a.n+1),ac(a.nnz),rr(rows?nr:0),mm(map?a.m:0),op(nr+1),bad(1);
 smp::Buf<double> av(a.nnz),bv(bc?a.m:0),ov(rp[nr]),act(bc?nr:0);::sync();stats[0]=smp::elapsed(t);
 t=smp::Clock::now();ar.set(a.r);ac.set(a.c);av.set(a.v);rr.set(rows);mm.set(map);op.set(rp);bv.set(bc);::sync();stats[1]=smp::elapsed(t);
 t=smp::Clock::now();launch_reduce(nr,{a.n,ar.p,ac.p,av.p},rr.p,mm.p,op.p,ov.p,bv.p,act.p,bad.p);::sync();stats[2]=smp::elapsed(t);
 t=smp::Clock::now();int fail;bad.get(&fail);if(fail)throw std::runtime_error("G4B cached CSR row counts differ");ov.get(out);act.get(action);stats[3]=smp::elapsed(t);
#ifdef __CUDACC__
 stats[4]=4.*(ar.n+double(ac.n)+rr.n+mm.n+op.n)+8.*(av.n+double(bv.n));stats[5]=8.*(ov.n+double(act.n))+4.;
#endif
 stats[6]=double(smp::peak_bytes);
}
// Fused flow-side restriction: A,D,G already reside in FlowSpace. The host
// supplies symbolic reduced row offsets and output buffers only. All arrays
// are per-call except the shared free map/list and BC vector (one upload).
struct HostReduction {int nr;const int*rp;double*out,*action;};
inline void flow_reduce(smp::Mat<double>&A,smp::Mat<double>&D,smp::Mat<double>&G,int nf,const int*free,const int*map,const double*bc,const HostReduction*red,double*stats){
 std::fill_n(stats,7,0.);if(nf<0||nf>A.n||A.n!=D.m||A.n!=G.n)throw std::runtime_error("G4B invalid flow restriction dimensions");
 auto t=smp::Clock::now();smp::Buf<int> ids(nf),fm(A.m),bad(1);smp::Buf<double> bv(A.m);::sync();stats[0]=smp::elapsed(t);
 t=smp::Clock::now();ids.set(free);fm.set(map);bv.set(bc);::sync();stats[1]=smp::elapsed(t);
#ifdef __CUDACC__
 stats[4]=4.*(nf+double(A.m))+8.*A.m;
#endif
 auto one=[&](smp::Mat<double>&M,const HostReduction&h,bool use_rows,bool use_map,bool use_bc){
  if(h.nr!=(use_rows?nf:M.n)||h.rp[0]!=0||h.rp[h.nr]<0||h.rp[h.nr]>M.v.n)throw std::runtime_error("G4B invalid fused reduced graph");
  auto tt=smp::Clock::now();smp::Buf<int> op(h.nr+1);smp::Buf<double> ov(h.rp[h.nr]),act(use_bc?h.nr:0);::sync();stats[0]+=smp::elapsed(tt);
  tt=smp::Clock::now();op.set(h.rp);::sync();stats[1]+=smp::elapsed(tt);
  tt=smp::Clock::now();launch_reduce(h.nr,M.view(),use_rows?ids.p:nullptr,use_map?fm.p:nullptr,op.p,ov.p,use_bc?bv.p:nullptr,act.p,bad.p);::sync();stats[2]+=smp::elapsed(tt);
  tt=smp::Clock::now();int fail;bad.get(&fail);if(fail)throw std::runtime_error("G4B fused cached CSR row counts differ");ov.get(h.out);act.get(h.action);stats[3]+=smp::elapsed(tt);
#ifdef __CUDACC__
  stats[4]+=4.*op.n;stats[5]+=8.*(ov.n+double(act.n))+4.;
#endif
 };
 one(A,red[0],true,true,true);one(D,red[1],false,true,true);one(G,red[2],true,false,false);stats[6]=double(smp::peak_bytes);
}
// FlowSpace already owns device matrices/fields. Stream only static values and
// cross rows, never upload dynamic values again. Scratch released before solve.
inline void static_add(smp::Mat<double>&A,smp::Mat<double>&D,smp::Mat<double>&G,smp::Buf<double>&nb,smp::Buf<double>&U,smp::Buf<double>&F,const smp::Desc*fixed,const double*snb,double*stats){
 std::fill_n(stats,7,0.);const int chunk=262144,rows=8192;auto t=smp::Clock::now();
 if(fixed[0].nnz!=A.v.n||fixed[1].nnz!=D.v.n||fixed[2].nnz!=G.v.n||fixed[3].n!=F.n||fixed[3].m!=U.n||nb.n==0)throw std::runtime_error("G4B static graph shape mismatch");
 int maxz=0;const auto& cross=fixed[3];for(int r=0;r<cross.n;r+=rows)maxz=std::max(maxz,cross.r[std::min(r+rows,cross.n)]-cross.r[r]);
 smp::Buf<double> scratch(std::max(maxz,std::min(chunk,std::max({A.v.n,D.v.n,G.v.n,nb.n}))));smp::Buf<int> rp(std::min(rows,cross.n)+1),ci(maxz);::sync();stats[0]=smp::elapsed(t);
 auto add=[&](smp::Buf<double>&v,const double*h){for(int k=0;k<v.n;k+=chunk){int m=std::min(chunk,v.n-k);auto tt=smp::Clock::now();upload(scratch.p,h+k,m);stats[1]+=smp::elapsed(tt);tt=smp::Clock::now();launch_add(m,v.p+k,scratch.p);::sync();stats[2]+=smp::elapsed(tt);
#ifdef __CUDACC__
 stats[4]+=8.*m;
#endif
 }};
 add(A.v,fixed[0].v);add(D.v,fixed[1].v);add(G.v,fixed[2].v);add(nb,snb);
 for(int r=0;r<cross.n;r+=rows){int m=std::min(rows,cross.n-r),base=cross.r[r],z=cross.r[r+m]-base;auto tt=smp::Clock::now();upload(rp.p,cross.r+r,m+1);upload(ci.p,cross.c+base,z);upload(scratch.p,cross.v+base,z);stats[1]+=smp::elapsed(tt);tt=smp::Clock::now();launch_cross(m,rp.p,ci.p,scratch.p,base,U.p,F.p+r);::sync();stats[2]+=smp::elapsed(tt);
#ifdef __CUDACC__
 stats[4]+=4.*(m+1+z)+8.*z;
#endif
 }
 stats[6]=double(smp::peak_bytes);
}
#undef GB_K
#undef GB_LOOP
#undef GB_RUN
}
