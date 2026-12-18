#pragma once
#include "tet_element.hpp"
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define AD __host__ __device__ inline
#else
#define AD inline
#endif
namespace tet {
struct Cell {int node[4]; int mask;}; // bit opposite wall vertex; topology supplied by mesh reader
struct CSR {int rows,cols;const int* row,*col;double* val;};
struct Request {int ne,np;const Cell* cells;const V* points;const double* u,*nut,*k;Params p;CSR A,B,D,G,C;double* rhs;WallState* states;int* err;int variant=0;int cross_mode=0,row_comp=-1,fast_interior=0;double* nodal=nullptr;const int* wall_offsets=nullptr;const Geo* geo_cache=nullptr;const Face* face_cache=nullptr;const int* face_cache_offsets=nullptr;const int* slot_cache=nullptr;bool bulk8_enabled=false;int kind9=0;const int* order9=nullptr;const int *ma8=nullptr,*md8=nullptr,*mg8=nullptr;};
AD void fail(int* err){
#ifdef __CUDA_ARCH__
 atomicExch(err,1);
#else
 *err=1;
#endif
}
AD void add(double* p,double v){
#ifdef __CUDA_ARCH__
 atomicAdd(p,v);
#else
 *p+=v;
#endif
}
AD int lookup(CSR m,int i,int j){int l=m.row[i],r=m.row[i+1];while(l<r){int t=(l+r)/2;if(m.col[t]<j)l=t+1;else r=t;}return l<m.row[i+1]&&m.col[l]==j?l:-1;}
AD void scatter(CSR m,int i,int j,double v,int* err){int s=lookup(m,i,j);if(s<0||!std::isfinite(v)){fail(err);return;}add(m.val+s,v);}
struct Work {Geo g; Face f[4];int nf,opp[4],id[12],pn[4];double u[12],nut[4],k[4];int slot[16];int element;};
// Isolated wall-state hook. This file is inserted into namespace tet in a separate source copy.
static const int* a4_host_index=nullptr;
static const WallState* a4_host_state=nullptr;
#ifdef __CUDACC__
static __device__ const int* a4_device_index=nullptr;
static __device__ const WallState* a4_device_state=nullptr;
#endif
AD WallState a4_wall_state(Request r,const Work& w,int e,int f){
#ifdef __CUDA_ARCH__
 const int* index=a4_device_index;const WallState* states=a4_device_state;
#else
 const int* index=a4_host_index;const WallState* states=a4_host_state;
#endif
 if(index&&states){int j=index[4*e+w.opp[f]];if(j>=0)return states[j];fail(r.err);}
 return wallstate(w.g,w.f,w.nf,f,w.u,w.k,r.p);
}
static_assert(sizeof(WallState)==8*sizeof(double),"Adaptive state ABI mismatch");
extern "C" int rans_a4_adaptive_set(int ni,const int* idx,int ns,const WallState* s){
 if(ni<=0||ns<=0||!idx||!s)return -1;
#ifdef __CUDACC__
 static int* di=nullptr;static WallState* ds=nullptr;static int nold=0,sold=0;
 if(ni!=nold||ns!=sold){if(di)cudaFree(di);if(ds)cudaFree(ds);di=nullptr;ds=nullptr;nold=sold=0;
  cudaError_t z=cudaMalloc((void**)&di,ni*sizeof(int));if(z!=cudaSuccess)return int(z);
  z=cudaMalloc((void**)&ds,ns*sizeof(WallState));if(z!=cudaSuccess)return int(z);
  z=cudaMemcpy(di,idx,ni*sizeof(int),cudaMemcpyHostToDevice);if(z!=cudaSuccess)return int(z);
  z=cudaMemcpyToSymbol(a4_device_index,&di,sizeof(di));if(z!=cudaSuccess)return int(z);
  z=cudaMemcpyToSymbol(a4_device_state,&ds,sizeof(ds));if(z!=cudaSuccess)return int(z);
  nold=ni;sold=ns;}
 return int(cudaMemcpy(ds,s,ns*sizeof(WallState),cudaMemcpyHostToDevice));
#else
 static std::vector<int> ii;static std::vector<WallState> ss;
 ii.assign(idx,idx+ni);ss.assign(s,s+ns);a4_host_index=ii.data();a4_host_state=ss.data();return 0;
#endif
}

AD bool load(Request r,int e,Work& w){
 w={};w.element=e;V x[4];auto c=r.cells[e];
 for(int i=0;i<4;i++){
  int j=c.node[i];if(j<0||j>=r.np)return false;w.pn[i]=j;
  if(!r.geo_cache)x[i]=r.points[j];
  w.nut[i]=r.nut[j];w.k[i]=r.k[j];for(int a=0;a<3;a++){w.id[4*a+i]=a*r.np+j;w.u[4*a+i]=r.u[w.id[4*a+i]];}
 }
 if(r.geo_cache)w.g=r.geo_cache[e];else if(!geometry(x,w.g))return false;
 for(int i=0;i<4;i++)if(c.mask&(1<<i)){
  w.opp[w.nf]=i;
  if(r.geo_cache)w.f[w.nf]=r.face_cache[r.face_cache_offsets[e]+w.nf];
  else{if(!face_geometry(x,i,w.f[w.nf]))return false;w.f[w.nf].free_slip=bool(c.mask&(1<<(i+4)));}
  w.nf++;
 }
 return true;
}
// All five momentum/pressure graphs are repetitions of the same nodal CSR.
// Find only 16 local nodal-pair slots per cell, rather than searching for
// each of the 304 entries independently. No global scatter-map allocation.
AD void make_slot(Request r,Work&w,int k){if(r.slot_cache){w.slot[k]=r.slot_cache[16*w.element+k];if(w.slot[k]<0)fail(r.err);return;}int i=k/4,j=k%4;int a=lookup(r.C,w.pn[i],w.pn[j]);w.slot[k]=a<0?-1:a-r.C.row[w.pn[i]];if(a<0)fail(r.err);}
AD void scatter_local(Request r,const Work&w,CSR m,int i,int j,int row,int col,int component,double v){
 if(!r.fast_interior){scatter(m,row,col,v,r.err);return;}
 int p=w.pn[i],width=r.C.row[p+1]-r.C.row[p],off=w.slot[4*i+j];if(off<0){fail(r.err);return;}
 int k=m.row[row]+component*width+off;
 if(k>=m.row[row+1]||m.col[k]!=col||!std::isfinite(v)){fail(r.err);return;}
 if(r.ma8){
  if(m.val==r.A.val)k=r.ma8[k];
  else if(m.val==r.D.val)k=r.md8[k];
  else if(m.val==r.G.val)k=r.mg8[k];
  if(k<0)return;
 }
 add(m.val+k,v);
}
// compact mode: retain diagonal component operators, lag cross action at the input velocity.
AD void store_A(Request r,const Work&w,int i,int j,double v){
 int a=i/4,b=j/4;
 if(r.cross_mode==2){if(a==r.row_comp)scatter_local(r,w,r.A,i%4,j%4,w.pn[i%4],w.id[j],b,v);return;}
 if(r.cross_mode==1){if(i%4==j%4)add(r.nodal+9*w.pn[i%4]+3*a+b,v);if(a!=b){add(r.rhs+w.id[i],-v*w.u[j]);return;}}
 scatter_local(r,w,r.A,i%4,j%4,w.id[i],w.id[j],r.cross_mode==1?0:b,v);
}
AD void store(Request r,const Work& w,int t,double v){
 if(t<144){store_A(r,w,t/12,t%12,v);return;}
 if(t<240){int k=t<192?t-144:t-192,i=k/12,j=k%12;scatter_local(r,w,t<192?r.B:r.D,i,j%4,w.pn[i],w.id[j],j/4,v);return;}
 if(t<288){int k=t-240,i=k/4,j=k%4;scatter_local(r,w,r.G,i%4,j,w.id[i],w.pn[j],0,v);return;}
 int k=t-288,i=k/4,j=k%4;scatter_local(r,w,r.C,i,j,w.pn[i],w.pn[j],0,v);
}
#ifndef NODALS_WALL_SPLIT
AD void wall(Request r,const Work& w,int e,int f){auto F=w.f[f];auto s=a4_wall_state(r,w,e,f);if(r.states)r.states[r.wall_offsets?r.wall_offsets[e]+f:4*e+w.opp[f]]=s;if(!std::isfinite(s.beta)||!std::isfinite(s.omega)){fail(r.err);return;}for(int i=0;i<9;i++){int a=i/3,j=F.local[i%3],row=w.id[4*a+j];double rhs=-F.area*s.beta*s.ut[a]/3;for(int l=0;l<9;l++){int b=l/3,k=F.local[l%3];double v=wall_matrix(F,s,i,l);store_A(r,w,4*a+j,4*b+k,v);rhs+=v*w.u[4*b+k];}add(r.rhs+row,rhs);}}
#else
AD int wall_state_index(Request r,const Work&w,int e,int f){return r.wall_offsets?r.wall_offsets[e]+f:4*e+w.opp[f];}
AD WallState wall_evaluate(Request r,const Work&w,int e,int f){auto s=a4_wall_state(r,w,e,f);if(r.states)r.states[wall_state_index(r,w,e,f)]=s;if(!std::isfinite(s.beta)||!std::isfinite(s.omega))fail(r.err);return s;}
AD void wall_apply(Request r,const Work&w,int f,WallState s){auto F=w.f[f];if(!std::isfinite(s.beta)||!std::isfinite(s.omega)){fail(r.err);return;}for(int i=0;i<9;i++){int a=i/3,j=F.local[i%3],row=w.id[4*a+j];double rhs=-F.area*s.beta*s.ut[a]/3;for(int l=0;l<9;l++){int b=l/3,k=F.local[l%3];double v=wall_matrix(F,s,i,l);store_A(r,w,4*a+j,4*b+k,v);rhs+=v*w.u[4*b+k];}add(r.rhs+row,rhs);}}
AD void wall(Request r,const Work&w,int e,int f){wall_apply(r,w,f,wall_evaluate(r,w,e,f));}
AD bool wall_split_active(Request r){return r.variant==1&&r.fast_interior>=2&&r.p.bf&&r.cross_mode==0&&r.states;}
AD void wall_state_cell(Request r,int e){Work w;if(!load(r,e,w)){fail(r.err);return;}for(int f=0;f<w.nf;f++)wall_evaluate(r,w,e,f);}
AD void wall_apply_cell(Request r,int e){Work w;if(!load(r,e,w)){fail(r.err);return;}for(int t=0;t<16;t++)make_slot(r,w,t);for(int f=0;f<w.nf;f++)wall_apply(r,w,f,r.states[wall_state_index(r,w,e,f)]);}
#ifdef __CUDACC__
__global__ void wall_state_kernel(Request r,const int*ids,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)wall_state_cell(r,ids[i]);}
__global__ void wall_traction_kernel(Request r,const int*ids,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)wall_apply_cell(r,ids[i]);}
#endif
#endif

AD int qcount(Request r,const Work&w){if(r.variant==0||r.variant==3)return 27;if(r.variant==2)return r.p.bf&&w.nf?36:1;return r.p.bf&&w.nf?27:(r.variant==4?31:4);}
AD bool prep(Request r,const Work&w,int q,Quad&z){if(r.variant!=2){bool bulk=!(r.p.bf&&w.nf);if(r.variant==4&&bulk)return prepare(w.g,w.f,w.nf,w.u,w.nut,r.p,q<4?q:q-4,z,q<4);return prepare(w.g,w.f,w.nf,w.u,w.nut,r.p,q,z,r.variant==1&&bulk);}z={};if(r.p.bf&&w.nf)rule_static_wall(q,z.N,z.w);else{for(int j=0;j<4;j++)z.N[j]=.25;z.w=1.;}z.w*=w.g.vol;basis(w.g,w.f,r.p.bf?w.nf:0,z.N,z.b);return true;}
AD double term(Request r,const Work&w,const Quad&z,int k,int q){if(r.variant!=2){Params p=r.p;bool split_rule=r.variant==4&&!(r.p.bf&&w.nf);if(split_rule&&q<4)p.gd=p.supg=p.pspg=0.;return entry(w.g,z,p,k,r.variant!=0,split_rule&&q>=4);}if(k<144){const auto&a=z.b[k/12];const auto&b=z.b[k%12];double v=-2./3*a.div*b.div;for(int d=0;d<3;d++)for(int e=0;e<3;e++)v+=a.g[d][e]*(b.g[d][e]+b.g[e][d]);return z.w*r.p.nu*v;}if(k<192)return -z.w*z.N[(k-144)/12]*z.b[(k-144)%12].div;return 0.;}
// Affine interior P1: exact algebraic reduction of the generic basis contractions.
// No change in quadrature or stabilization coefficients.
struct BulkQuad {double N[4],w,nu,tm,tc,adv[4],strong[12][3];};
AD bool bulk_prep(Request r,const Work&w,int q,BulkQuad&z){
 z={};rule_light(q,z.N,z.w);z.w*=w.g.vol;V wind{},gn{};z.nu=r.p.nu;
 for(int i=0;i<4;i++){z.nu+=w.nut[i]*z.N[i];for(int a=0;a<3;a++){wind[a]+=z.N[i]*w.u[4*a+i];gn[a]+=w.nut[i]*w.g.g[i][a];}}
 double m=36*z.nu*z.nu*w.g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)m+=wind[a]*w.g.metric[a][b]*wind[b];z.tm=1/sqrt(m);z.tc=1/(z.tm*w.g.g2);
 if(!(z.nu>0)||!std::isfinite(z.tm)||!std::isfinite(z.tc))return false;
 for(int j=0;j<4;j++){auto g=w.g.g[j];z.adv[j]=dot(wind,g);double v=z.adv[j]-dot(gn,g);for(int b=0;b<3;b++)for(int a=0;a<3;a++)z.strong[4*b+j][a]=(a==b?v:0.)-gn[b]*g[a]+2./3*gn[a]*g[b];}
 return true;
}
AD double bulk_term(Request r,const Work&w,const BulkQuad&z,int k){
 if(k<144){int i=k/12,j=k%12,a=i/4,b=j/4;auto gi=w.g.g[i%4],gj=w.g.g[j%4];double vm=(a==b?dot(gi,gj):0.)+gi[b]*gj[a]-2./3*gi[a]*gj[b];return z.w*((z.nu-r.p.nu)*vm+(a==b?z.N[i%4]*z.adv[j%4]:0.)+r.p.gd*z.tc*gi[a]*gj[b]+r.p.supg*z.tm*z.adv[i%4]*z.strong[j][a]);}
 if(k<192)return 0.;
 if(k<240){int i=(k-192)/12,j=(k-192)%12;double v=0.;for(int a=0;a<3;a++)v+=w.g.g[i][a]*z.strong[j][a];return -z.w*r.p.pspg*z.tm*v;}
 if(k<288){int i=(k-240)/4,j=(k-240)%4;return z.w*r.p.supg*z.tm*z.adv[i%4]*w.g.g[j][i/4];}
 return z.w*r.p.pspg*z.tm*dot(w.g.g[(k-288)/4],w.g.g[(k-288)%4]);
}
// M6F: affine interior integrated moments. The only quadrature left is
// the nonlinear tau_M/tau_C weighting; Galerkin advection and diffusion
// are integrated analytically. Common scalar moments are computed once.
struct MomentQuad {double tm,tc,adv[4];};
struct MomentData {V gn;double nu_int,tm_int,tc_int,adv_tm[4],conv[16],advadv[16],gg[16];};
AD bool moment_q(Request r,const Work&w,int q,MomentQuad&z){
 double N[4],wt;rule_light(q,N,wt);V wind{};double nu=r.p.nu;
 for(int i=0;i<4;i++){nu+=N[i]*w.nut[i];for(int a=0;a<3;a++)wind[a]+=N[i]*w.u[4*a+i];}
 double m=36*nu*nu*w.g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)m+=wind[a]*w.g.metric[a][b]*wind[b];
 double tm=1/sqrt(m),tc=1/(tm*w.g.g2);if(!(nu>0)||!std::isfinite(tm)||!std::isfinite(tc))return false;
 z.tm=wt*w.g.vol*tm;z.tc=wt*w.g.vol*tc;for(int j=0;j<4;j++)z.adv[j]=dot(wind,w.g.g[j]);return true;
}
AD void moment_pair(const Work&w,const MomentQuad*z,MomentData&m,int k){
 int i=k/4,j=k%4;auto gi=w.g.g[i],gj=w.g.g[j];
 V us{};for(int a=0;a<3;a++){us[a]=w.u[4*a+i];for(int l=0;l<4;l++)us[a]+=w.u[4*a+l];}
 m.conv[k]=w.g.vol/20*dot(us,gj);m.gg[k]=dot(gi,gj);double v=0.;for(int q=0;q<4;q++)v+=z[q].tm*z[q].adv[i]*z[q].adv[j];m.advadv[k]=v;
 if(k<4){double a=0.;for(int q=0;q<4;q++)a+=z[q].tm*z[q].adv[k];m.adv_tm[k]=a;}
 if(k==0){m.gn={};m.nu_int=0.;m.tm_int=0.;m.tc_int=0.;for(int l=0;l<4;l++){m.nu_int+=w.g.vol*.25*w.nut[l];for(int a=0;a<3;a++)m.gn[a]+=w.nut[l]*w.g.g[l][a];m.tm_int+=z[l].tm;m.tc_int+=z[l].tc;}}
}
AD double moment_viscstrong(const MomentData&m,V gj,int a,int b){return -(a==b?dot(m.gn,gj):0.)-m.gn[b]*gj[a]+2./3*m.gn[a]*gj[b];}
AD double moment_entry(Request r,const Work&w,const MomentData&m,int k){
 if(k<144){int i=k/12,j=k%12,a=i/4,b=j/4,ii=i%4,jj=j%4,ij=4*ii+jj;auto gi=w.g.g[ii],gj=w.g.g[jj];
 double vm=(a==b?m.gg[ij]:0.)+gi[b]*gj[a]-2./3*gi[a]*gj[b];
 return m.nu_int*vm+(a==b?m.conv[ij]+r.p.supg*m.advadv[ij]:0.)+r.p.gd*m.tc_int*gi[a]*gj[b]+r.p.supg*m.adv_tm[ii]*moment_viscstrong(m,gj,a,b);}
 if(k<192)return 0.;
 if(k<240){int i=(k-192)/12,j=(k-192)%12,b=j/4,jj=j%4;auto gi=w.g.g[i],gj=w.g.g[jj];double v=0.;for(int a=0;a<3;a++)v+=gi[a]*moment_viscstrong(m,gj,a,b);return -r.p.pspg*(gi[b]*m.adv_tm[jj]+m.tm_int*v);}
 if(k<288){int i=(k-240)/4,j=(k-240)%4;return r.p.supg*m.adv_tm[i%4]*w.g.g[j][i/4];}
 return r.p.pspg*m.tm_int*m.gg[k-288];
}
AD bool use_bulk(Request r,const Work&w){return r.fast_interior&&r.variant==1&&!(r.p.bf&&w.nf);}
#ifdef NODALS_BF3_LR
#include "bf3_lowrank.hpp"
#endif
// One warp per tet. Each half warp processes all 16 nodal pairs of
// one component at a time. Static B has no dynamic contribution.
AD void p8pair(Request r,const Work&w,const MomentData&m,int lane){
 int ij=lane%16,i=ij/4,j=ij%4;
 int k=lane/16;
 for(int b=k;b<16;b+=2){
  int entry=b<9?12*(4*(b/3)+i)+4*(b%3)+j:
            b<12?192+12*i+4*(b-9)+j:
            b<15?240+4*(4*(b-12)+i)+j:288+ij;
  double v=moment_entry(r,w,m,entry);
  if(v!=0)store(r,w,entry,v);
 }
}
#ifdef __CUDACC__
__global__ void bulk8(Request r,const int*ids,int n){
 int warp=threadIdx.x/32,t=threadIdx.x%32,index=blockIdx.x*4+warp;
 if(index>=n)return;
 __shared__ Work ww[4];__shared__ MomentQuad qq[4][4];__shared__ MomentData mm[4];
 Work&w=ww[warp];MomentQuad*z=qq[warp];MomentData&m=mm[warp];
 int e=ids[index];
 if(t<4)w.pn[t]=r.cells[e].node[t];
 if(t<16)w.slot[t]=r.slot_cache[16*e+t];
 const Geo&g=r.geo_cache[e];
 if(t<12)w.g.g[t/3][t%3]=g.g[t/3][t%3];
 else if(t<21)w.g.metric[(t-12)/3][(t-12)%3]=g.metric[(t-12)/3][(t-12)%3];
 else if(t==21)w.g.m2=g.m2;
 else if(t==22)w.g.g2=g.g2;
 else if(t==23)w.g.vol=g.vol;
 __syncwarp();
 if(t<12){int id=(t/4)*r.np+w.pn[t%4];w.id[t]=id;w.u[t]=r.u[id];}
 else if(t<16)w.nut[t-12]=r.nut[w.pn[t-12]];
 __syncwarp();
 bool ok=t>=4||moment_q(r,w,t,z[t]);
 if(!__all_sync(0xffffffffu,ok)){if(!t)fail(r.err);return;}
 __syncwarp();
 if(t<16)moment_pair(w,z,m,t);
 __syncwarp();
 p8pair(r,w,m,t);
}
#endif

// Compute block destinations from validated component-major CSR stripes.
template<bool exclusive> AD void emit9(double*dst,double v,int*bad){
 if(!std::isfinite(v)){fail(bad);return;}
 if(v!=0){if(exclusive)*dst+=v;else add(dst,v);}
}
AD int entry9(int i,int j,int b){
 return b<9?12*(4*(b/3)+i)+4*(b%3)+j:b<12?192+12*i+4*(b-9)+j:b<15?240+4*(4*(b-12)+i)+j:288+4*i+j;
}
AD double* ptr9(const Request&r,int b,int rp,int width,int off,int nz){
 if(b<9)return r.A.val+3*((b/3)*nz+rp)+(b%3)*width+off;
 if(b<12)return r.D.val+3*rp+(b-9)*width+off;
 if(b<15)return r.G.val+(b-12)*nz+rp+off;
 return r.C.val+rp+off;
}
// Kind 1 direct slots, 2 half warp, 3 node-disjoint colours,
// 4 half warp with explicitly shared contractions, 5 coloured version of 4.
// 10..16 are diagnostic-only. No writes to primary fields.
template<int Kind> AD double pair9(const Request&r,const Work&w,const MomentData&m,int t){
 constexpr bool exclusive=Kind==3||Kind==5;
 constexpr bool half=Kind==2||Kind==4||Kind==5;
 int ij=t%16,i=ij/4,j=ij%4,row=w.pn[i],off=w.slot[ij];
 int rp=r.C.row[row],width=r.C.row[row+1]-rp,nz=r.C.row[r.np];
 double sum=0;
 if constexpr(Kind==4||Kind==5){
  V gi=w.g.g[i],gj=w.g.g[j];
  double gnd=dot(m.gn,gj);
  #pragma unroll
  for(int b=0;b<3;b++){
   double dv=0;
   #pragma unroll
   for(int a=0;a<3;a++){
    double visc=-(a==b?gnd:0.)-m.gn[b]*gj[a]+2./3*m.gn[a]*gj[b];
    double vm=(a==b?m.gg[ij]:0.)+gi[b]*gj[a]-2./3*gi[a]*gj[b];
    double v=m.nu_int*vm+(a==b?m.conv[ij]+r.p.supg*m.advadv[ij]:0.)
       +r.p.gd*m.tc_int*gi[a]*gj[b]+r.p.supg*m.adv_tm[i]*visc;
    emit9<exclusive>(ptr9(r,3*a+b,rp,width,off,nz),v,r.err);
    dv+=gi[a]*visc;
   }
   emit9<exclusive>(ptr9(r,9+b,rp,width,off,nz),-r.p.pspg*(gi[b]*m.adv_tm[j]+m.tm_int*dv),r.err);
   emit9<exclusive>(ptr9(r,12+b,rp,width,off,nz),r.p.supg*m.adv_tm[i]*gj[b],r.err);
  }
  emit9<exclusive>(ptr9(r,15,rp,width,off,nz),r.p.pspg*m.tm_int*m.gg[ij],r.err);
 }else{
  for(int b=half?0:t/16;b<16;b+=half?1:2){
   if((Kind==14&&b>=9)||(Kind==15&&b<9))continue;
   int k=entry9(i,j,b);
   if constexpr(Kind==12){
    // Include the same destination checks as the PERF8 scatter.
    int row9=b<9?w.id[4*(b/3)+i]:b>=12&&b<15?w.id[4*(b-12)+i]:row;
    int col9=b<12?w.id[4*(b%3)+j]:w.pn[j];
    CSR mat=b<9?r.A:b<12?r.D:b<15?r.G:r.C;
    int pos=mat.row[row9]+(b<12?b%3:0)*width+off;
    if(pos>=mat.row[row9+1]||mat.col[pos]!=col9)fail(r.err);
    sum+=double(pos+1)*(b+1);
   }else if constexpr(Kind==13){
    store(r,w,k,w.u[0]*1.e-5+double(b+1)*.001);
   }else{
    double v=moment_entry(r,w,m,k);
    if constexpr(Kind==11)sum+=v*v;
    else if constexpr(Kind==14||Kind==15){if(v!=0)store(r,w,k,v);}
    else emit9<exclusive>(ptr9(r,b,rp,width,off,nz),v,r.err);
   }
  }
 }
 return sum;
}
#ifdef __CUDACC__
template<int Kind> __global__ void bulk9(Request r,const int*ids,int n,double*out){
 constexpr int lanes=(Kind==2||Kind==4||Kind==5)?16:32;
 constexpr int groups=128/lanes;
 int group=threadIdx.x/lanes,t=threadIdx.x%lanes,index=blockIdx.x*groups+group;
 if(index>=n)return;
 unsigned mask=lanes==32?0xffffffffu:(0xffffu<<((group&1)*16));
 __shared__ Work ww[groups];__shared__ MomentQuad qq[groups][4];__shared__ MomentData mm[groups];
 Work&w=ww[group];MomentQuad*z=qq[group];MomentData&m=mm[group];
 int e=ids[index];
 if(t<4)w.pn[t]=r.cells[e].node[t];
 if(t<16)w.slot[t]=r.slot_cache[16*e+t];
 const Geo&g=r.geo_cache[e];
 for(int v=t;v<24;v+=lanes){
  if(v<12)w.g.g[v/3][v%3]=g.g[v/3][v%3];
  else if(v<21)w.g.metric[(v-12)/3][(v-12)%3]=g.metric[(v-12)/3][(v-12)%3];
  else if(v==21)w.g.m2=g.m2;
  else if(v==22)w.g.g2=g.g2;
  else w.g.vol=g.vol;
 }
 __syncwarp(mask);
 if(t<12){int id=t/4*r.np+w.pn[t%4];w.id[t]=id;w.u[t]=r.u[id];}
 else if(t<16)w.nut[t-12]=r.nut[w.pn[t-12]];
 __syncwarp(mask);
 double v=0;
 if constexpr(Kind==10){
  if(t<12)v=w.u[t]+w.g.g[t/3][t%3];
  if(t<16)v+=double(w.slot[t]);
  if(t>=12&&t<16)v+=w.nut[t-12];
  if(t>=12&&t<21)v+=w.g.metric[(t-12)/3][(t-12)%3];
  if(t==21)v+=w.g.m2+w.g.g2+w.g.vol;
 }else if constexpr(Kind==12||Kind==13){
  v=pair9<Kind>(r,w,m,t);
 }else{
  bool ok=t>=4||moment_q(r,w,t,z[t]);
  if(!__all_sync(mask,ok)){if(!t)fail(r.err);return;}
  __syncwarp(mask);
  if(t<16)moment_pair(w,z,m,t);
  __syncwarp(mask);
  if constexpr(Kind==16){
   if(t<16)v=m.conv[t]+m.advadv[t]+m.gg[t];
   if(t<4)v+=m.adv_tm[t];
   if(t==0)v+=m.tm_int+m.tc_int+m.nu_int+dot(m.gn,m.gn);
  }else v=pair9<Kind>(r,w,m,t);
 }
 if constexpr(Kind==10||Kind==11||Kind==12||Kind==16){
  for(int d=16;d;d/=2)v+=__shfl_down_sync(mask,v,d);
  if(!t)out[index]=v;
 }
}
inline cudaError_t launch9(int kind,Request r,const int*ids,int n,double*out=nullptr){
 if(n<=0)return cudaSuccess;
 #define P9CALL(K,G) case K: bulk9<K><<<(n+G-1)/G,128>>>(r,ids,n,out);break
 switch(kind){
  case 0:bulk8<<<(n+3)/4,128>>>(r,ids,n);break;
  P9CALL(1,4);P9CALL(2,8);P9CALL(3,4);P9CALL(4,8);P9CALL(5,8);
  P9CALL(10,4);P9CALL(11,4);P9CALL(12,4);P9CALL(13,4);
  P9CALL(14,4);P9CALL(15,4);P9CALL(16,4);
  default:return cudaErrorInvalidValue;
 }
 #undef P9CALL
 return cudaGetLastError();
}
#endif


struct V10 {float x[3]; AD float& operator[](int i){return x[i];} AD float operator[](int i)const{return x[i];}};
AD float dot(V10 a,V10 b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Work10 {struct {V10 g[4];float metric[3][3],m2,g2,vol;} g;int pn[4],slot[16];float u[12],nut[4],k[4];};
AD void rule_light10(int q,float*N,float&wt){double v[4],w;rule_light(q,v,w);wt=float(w);for(int i=0;i<4;i++)N[i]=float(v[i]);}
AD void convert10(const Work&v,Work10&w){
 for(int i=0;i<4;i++){w.pn[i]=v.pn[i];w.k[i]=v.k[i];w.nut[i]=v.nut[i];
 for(int d=0;d<3;d++){w.g.g[i][d]=v.g.g[i][d];w.u[4*d+i]=v.u[4*d+i];}}
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)w.g.metric[i][j]=v.g.metric[i][j];
 w.g.vol=v.g.vol;w.g.m2=v.g.m2;w.g.g2=v.g.g2;
}
struct MomentQuad10 {float tm,tc,adv[4];};
struct MomentData10 {V10 gn;float nu_int,tm_int,tc_int,adv_tm[4],conv[16],advadv[16],gg[16];};
AD bool moment_q10(Request r,const Work10&w,int q,MomentQuad10&z){
 float N[4],wt;rule_light10(q,N,wt);V10 wind{};float nu=float(r.p.nu);
 for(int i=0;i<4;i++){nu+=N[i]*w.nut[i];for(int a=0;a<3;a++)wind[a]+=N[i]*w.u[4*a+i];}
 float m=36*nu*nu*w.g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)m+=wind[a]*w.g.metric[a][b]*wind[b];
 float tm=1/sqrtf(m),tc=1/(tm*w.g.g2);if(!(nu>0)||!std::isfinite(tm)||!std::isfinite(tc))return false;
 z.tm=wt*w.g.vol*tm;z.tc=wt*w.g.vol*tc;for(int j=0;j<4;j++)z.adv[j]=dot(wind,w.g.g[j]);return true;
}
AD void moment_pair10(const Work10&w,const MomentQuad10*z,MomentData10&m,int k){
 int i=k/4,j=k%4;auto gi=w.g.g[i],gj=w.g.g[j];
 V10 us{};for(int a=0;a<3;a++){us[a]=w.u[4*a+i];for(int l=0;l<4;l++)us[a]+=w.u[4*a+l];}
 m.conv[k]=w.g.vol/20*dot(us,gj);m.gg[k]=dot(gi,gj);float v=0.f;for(int q=0;q<4;q++)v+=z[q].tm*z[q].adv[i]*z[q].adv[j];m.advadv[k]=v;
 if(k<4){float a=0.f;for(int q=0;q<4;q++)a+=z[q].tm*z[q].adv[k];m.adv_tm[k]=a;}
 if(k==0){m.gn={};m.nu_int=0.f;m.tm_int=0.f;m.tc_int=0.f;for(int l=0;l<4;l++){m.nu_int+=w.g.vol*.25f*w.nut[l];for(int a=0;a<3;a++)m.gn[a]+=w.nut[l]*w.g.g[l][a];m.tm_int+=z[l].tm;m.tc_int+=z[l].tc;}}
}
AD void pair10(const Request&r,const Work10&w,const MomentData10&m,int t){constexpr bool exclusive=false;
 int ij=t%16,i=ij/4,j=ij%4,row=w.pn[i],off=w.slot[ij];
 int rp=r.C.row[row],width=r.C.row[row+1]-rp,nz=r.C.row[r.np];
  V10 gi=w.g.g[i],gj=w.g.g[j];
  float gnd=dot(m.gn,gj);
  #pragma unroll
  for(int b=0;b<3;b++){
   float dv=0;
   #pragma unroll
   for(int a=0;a<3;a++){
    float visc=-(a==b?gnd:0.f)-m.gn[b]*gj[a]+2.f/3*m.gn[a]*gj[b];
    float vm=(a==b?m.gg[ij]:0.f)+gi[b]*gj[a]-2.f/3*gi[a]*gj[b];
    float v=m.nu_int*vm+(a==b?m.conv[ij]+float(r.p.supg)*m.advadv[ij]:0.f)
       +float(r.p.gd)*m.tc_int*gi[a]*gj[b]+float(r.p.supg)*m.adv_tm[i]*visc;
    emit9<exclusive>(ptr9(r,3*a+b,rp,width,off,nz),v,r.err);
    dv+=gi[a]*visc;
   }
   emit9<exclusive>(ptr9(r,9+b,rp,width,off,nz),-float(r.p.pspg)*(gi[b]*m.adv_tm[j]+m.tm_int*dv),r.err);
   emit9<exclusive>(ptr9(r,12+b,rp,width,off,nz),float(r.p.supg)*m.adv_tm[i]*gj[b],r.err);
  }
  emit9<exclusive>(ptr9(r,15,rp,width,off,nz),float(r.p.pspg)*m.tm_int*m.gg[ij],r.err);
}
#ifdef __CUDACC__
__global__ void bulk10(Request r,const int*ids,int n){constexpr int lanes=16;
 constexpr int groups=128/lanes;
 int group=threadIdx.x/lanes,t=threadIdx.x%lanes,index=blockIdx.x*groups+group;
 if(index>=n)return;
 unsigned mask=lanes==32?0xffffffffu:(0xffffu<<((group&1)*16));
 __shared__ Work10 ww[groups];__shared__ MomentQuad10 qq[groups][4];__shared__ MomentData10 mm[groups];
 Work10&w=ww[group];MomentQuad10*z=qq[group];MomentData10&m=mm[group];
 int e=ids[index];
 if(t<4)w.pn[t]=r.cells[e].node[t];
 if(t<16)w.slot[t]=r.slot_cache[16*e+t];
 const Geo&g=r.geo_cache[e];
 for(int v=t;v<24;v+=lanes){
  if(v<12)w.g.g[v/3][v%3]=g.g[v/3][v%3];
  else if(v<21)w.g.metric[(v-12)/3][(v-12)%3]=g.metric[(v-12)/3][(v-12)%3];
  else if(v==21)w.g.m2=g.m2;
  else if(v==22)w.g.g2=g.g2;
  else w.g.vol=g.vol;
 }
 __syncwarp(mask);
 if(t<12){int id=t/4*r.np+w.pn[t%4];w.u[t]=r.u[id];}
 else if(t<16)w.nut[t-12]=r.nut[w.pn[t-12]];
 __syncwarp(mask);
  bool ok=t>=4||moment_q10(r,w,t,z[t]);
  if(!__all_sync(mask,ok)){if(!t)fail(r.err);return;}
  __syncwarp(mask);
  if(t<16)moment_pair10(w,z,m,t);
  __syncwarp(mask);
 pair10(r,w,m,t);
}
#endif
inline void assemble_cpu(Request r){for(int x9=0;x9<r.ne;x9++){int e=r.order9?r.order9[x9]:x9;Work w;if(!load(r,e,w)){fail(r.err);return;}double sum[entries]={};if(r.fast_interior)for(int t=0;t<16;t++)make_slot(r,w,t);
#ifdef NODALS_BF3_LR
if(lr_active(r,w)){if(!lr_cpu(r,w,sum)){fail(r.err);return;}}else
#endif
if(use_bulk(r,w)&&r.fast_interior>=2){if(r.kind9==6){Work10 f;convert10(w,f);for(int i=0;i<16;i++)f.slot[i]=w.slot[i];
 MomentQuad10 z[4];MomentData10 m;for(int q=0;q<4;q++)if(!moment_q10(r,f,q,z[q])){fail(r.err);return;}
 for(int i=0;i<16;i++)moment_pair10(f,z,m,i);
 for(int i=0;i<16;i++)pair10(r,f,m,i);continue;}MomentQuad z[4];MomentData m;for(int q=0;q<4;q++)if(!moment_q(r,w,q,z[q])){fail(r.err);return;}for(int t=0;t<16;t++)moment_pair(w,z,m,t);if(r.kind9){
     for(int lane=0;lane<(r.kind9==1||r.kind9==3?32:16);lane++){
      switch(r.kind9){
       case 1:pair9<1>(r,w,m,lane);break;
       case 2:pair9<2>(r,w,m,lane);break;
       case 3:pair9<3>(r,w,m,lane);break;
       case 4:pair9<4>(r,w,m,lane);break;
       case 5:pair9<5>(r,w,m,lane);break;
      }
     }continue;
    }if(r.bulk8_enabled){for(int lane=0;lane<32;lane++)p8pair(r,w,m,lane);continue;}for(int t=0;t<entries;t++)sum[t]=moment_entry(r,w,m,t);}else if(use_bulk(r,w)){for(int q=0;q<4;q++){BulkQuad z;if(!bulk_prep(r,w,q,z)){fail(r.err);return;}for(int t=0;t<entries;t++)sum[t]+=bulk_term(r,w,z,t);}}else for(int q=0;q<qcount(r,w);q++){Quad z;if(!prep(r,w,q,z)){fail(r.err);return;}for(int t=0;t<entries;t++)sum[t]+=term(r,w,z,t,q);}for(int t=0;t<entries;t++)if(sum[t]!=0)store(r,w,t,sum[t]);if(r.variant!=2)for(int f=0;f<w.nf;f++)wall(r,w,e,f);}}
#ifdef __CUDACC__
// H470-style one block per cell; shared quadrature state, no persistent scatter map.
__global__ void volume_kernel(Request r,const int* ids){int e=ids?ids[blockIdx.x]:blockIdx.x,t=threadIdx.x;if(e>=r.ne)return;__shared__ Work w;__shared__ Quad z;__shared__ int bad;double sum[3]={};if(t==0)bad=!load(r,e,w);__syncthreads();if(bad){if(!t)fail(r.err);return;}if(r.fast_interior){if(t<16)make_slot(r,w,t);__syncthreads();}if(use_bulk(r,w)){
 __shared__ BulkQuad bz[4];if(t<4&&!bulk_prep(r,w,t,bz[t]))atomicExch(&bad,1);__syncthreads();if(bad){if(!t)fail(r.err);return;}
 for(int a=0;a<3;a++){int k=t+128*a;if(k<entries)for(int q=0;q<4;q++)sum[a]+=bulk_term(r,w,bz[q],k);}
 }else for(int q=0;q<qcount(r,w);q++){if(!t)bad=!prep(r,w,q,z);__syncthreads();if(bad){if(!t)fail(r.err);return;}for(int a=0;a<3;a++){int k=t+128*a;if(k<entries)sum[a]+=term(r,w,z,k,q);}__syncthreads();}if(r.cross_mode==1){
 // Reduce cross-component actions by element row before the global atomic.
 __shared__ double cross_action[144];
 for(int a=0;a<3;a++){int k=t+128*a;if(k>=entries)continue;if(k<144){int i=k/12,j=k%12;if(i/4!=j/4){cross_action[k]=sum[a]*w.u[j];if(i%4==j%4&&sum[a]!=0)add(r.nodal+9*w.pn[i%4]+3*(i/4)+j/4,sum[a]);}else{cross_action[k]=0.;if(sum[a]!=0)store(r,w,k,sum[a]);}}else if(sum[a]!=0)store(r,w,k,sum[a]);}
 __syncthreads();if(t<12){double v=0.;for(int j=0;j<12;j++)v+=cross_action[12*t+j];if(v!=0)add(r.rhs+w.id[t],-v);}
 }else for(int a=0;a<3;a++){int k=t+128*a;if(k<entries&&sum[a]!=0)store(r,w,k,sum[a]);}if(r.variant!=2&&t<w.nf)wall(r,w,e,t);}
// Separate launch for the interior group. Wall cells use the original generic
// kernel and retain all BF3 quadrature and traction terms.
__global__ void moment_kernel(Request r,const int* ids){
 int e=ids[blockIdx.x],t=threadIdx.x;__shared__ Work w;__shared__ MomentQuad q[4];__shared__ MomentData m;__shared__ int bad;
 if(!t)bad=!load(r,e,w);__syncthreads();if(bad){if(!t)fail(r.err);return;}
 if(t<16)make_slot(r,w,t);if(t<4&&!moment_q(r,w,t,q[t]))atomicExch(&bad,1);__syncthreads();if(bad){if(!t)fail(r.err);return;}
 if(t<16)moment_pair(w,q,m,t);__syncthreads();
 double sum[3]={};for(int a=0;a<3;a++){int k=t+128*a;if(k<entries)sum[a]=moment_entry(r,w,m,k);}
 if(r.cross_mode==1){__shared__ double cross_action[144];
  for(int a=0;a<3;a++){int k=t+128*a;if(k>=entries)continue;if(k<144){int i=k/12,j=k%12;if(i/4!=j/4){cross_action[k]=sum[a]*w.u[j];if(i%4==j%4&&sum[a]!=0)add(r.nodal+9*w.pn[i%4]+3*(i/4)+j/4,sum[a]);}else{cross_action[k]=0.;if(sum[a]!=0)store(r,w,k,sum[a]);}}else if(sum[a]!=0)store(r,w,k,sum[a]);}
  __syncthreads();if(t<12){double v=0.;for(int j=0;j<12;j++)v+=cross_action[12*t+j];if(v!=0)add(r.rhs+w.id[t],-v);}
 }else for(int a=0;a<3;a++){int k=t+128*a;if(k<entries&&sum[a]!=0)store(r,w,k,sum[a]);}
}
// G5A: four independent warp-owned tetrahedra per CTA. Same algebra.
__global__ void moment_warp_kernel(Request r,const int* ids,int count){
 const int warp=threadIdx.x/32,t=threadIdx.x%32,index=4*blockIdx.x+warp;
 if(index>=count)return; // Entire warp has the same predicate.
 __shared__ Work work[4];__shared__ MomentQuad quad[4][4];
 __shared__ MomentData moments[4];__shared__ int invalid[4];
 __shared__ double cross[4][144];
 Work &w=work[warp];MomentQuad *q=quad[warp];MomentData &m=moments[warp];int &bad=invalid[warp];
 const int e=ids[index];
 if(t==0)bad=!load(r,e,w);__syncwarp();if(bad){if(!t)fail(r.err);return;}
 if(t<16)make_slot(r,w,t);if(t<4&&!moment_q(r,w,t,q[t]))atomicExch(&bad,1);
 __syncwarp();if(bad){if(!t)fail(r.err);return;}
 if(t<16)moment_pair(w,q,m,t);__syncwarp();
 for(int k=t;k<entries;k+=32){double v=moment_entry(r,w,m,k);
  if(r.cross_mode==1&&k<144){int i=k/12,j=k%12;
   if(i/4!=j/4){cross[warp][k]=v*w.u[j];if(i%4==j%4&&v!=0)add(r.nodal+9*w.pn[i%4]+3*(i/4)+j/4,v);}
   else{cross[warp][k]=0.;if(v!=0)store(r,w,k,v);}
  }else if(v!=0)store(r,w,k,v);
 }
 if(r.cross_mode==1){__syncwarp();if(t<12){double v=0.;for(int j=0;j<12;j++)v+=cross[warp][12*t+j];if(v!=0)add(r.rhs+w.id[t],-v);}}
}
inline cudaError_t assemble_cuda_moments(Request r,const int* bulk,int nbulk,const int* wallids,int nwall,cudaStream_t stream=0){
 if(nbulk){if(r.bulk8_enabled)bulk8<<<(nbulk+3)/4,128,0,stream>>>(r,bulk,nbulk);else if(r.fast_interior==3)moment_warp_kernel<<<(nbulk+3)/4,128,0,stream>>>(r,bulk,nbulk);else moment_kernel<<<nbulk,128,0,stream>>>(r,bulk);auto status=cudaGetLastError();if(status!=cudaSuccess)return status;}
 if(nwall){
#ifdef NODALS_BF3_LR
 if(r.p.bf&&r.variant==1&&r.fast_interior>=2&&r.cross_mode==0)lr_wall_kernel<<<nwall,128,0,stream>>>(r,wallids);else
#endif
 volume_kernel<<<nwall,128,0,stream>>>(r,wallids);return cudaGetLastError();}return cudaSuccess;
}
inline cudaError_t assemble_cuda(Request r,cudaStream_t stream=0){if(r.ne>0)volume_kernel<<<r.ne,128,0,stream>>>(r,nullptr);return cudaGetLastError();}
#endif
}
#undef AD
