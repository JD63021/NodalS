#include <cstdlib>
#include <cstring>
#ifdef SMP_PMIS
#include "pmis_adapter.hpp"
#endif
#include "simple_native.hpp"
extern "C" int simple_solve(const smp::Desc*m,const smp::LevelDesc*l,int nl,const int*off,int nc,const int*ids,const double*diag,const double*inv,const double*f,const double*g,double*u,double*p,smp::Params par,smp::Result*out,int*done,char*msg,int cap){try{smp::solve(m,l,nl,off,nc,ids,diag,inv,f,g,u,p,par,out,done);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int simple_is_cuda(){
#ifdef __CUDACC__
return 1;
#else
return 0;
#endif
}

extern "C" void simple_profile(double*out){out[0]=smp::setup_seconds;out[1]=smp::solve_seconds;out[2]=double(smp::peak_bytes);}

#include "block_schur.hpp"
extern "C" int simple_block_schur(smp::Desc b,const double*xyz,const double*h,int nf,smp::Desc c,const int*er,double*out,char*msg,int cap){try{smp::block_schur(b,xyz,h,nf,c,er,out);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" double simple_schur_peak(){return smp::schur_peak;}

extern "C" int simple_pmis_available(){
#ifdef SMP_PMIS
return 1;
#else
return 0;
#endif
}
extern "C" void simple_pmis_config(int smoother,double theta,int pmax,int terminal,double omega,int sweeps,int interval,int fine){
#ifdef SMP_PMIS
smp::pmis_smoother=smoother;smp::pmis_theta=theta;smp::pmis_pmax=pmax;smp::pmis_terminal=terminal;smp::pmis_omega=omega;smp::pmis_sweeps=sweeps;smp::pmis_interval=interval;smp::pmis_refresh_fine=fine;
#endif
}
extern "C" int simple_pmis_profile(double*out,int*levels,int cap){
#ifdef SMP_PMIS
out[0]=smp::pmis_build_s;out[1]=smp::pmis_refresh_s;out[2]=double(smp::pmis_bytes());if(!smp::pmis_session)return 0;int n=std::min(cap,(int)smp::pmis_session->level_sizes.size());std::copy_n(smp::pmis_session->level_sizes.begin(),n,levels);return n;
#else
out[0]=out[1]=out[2]=0;return 0;
#endif
}
extern "C" void simple_pmis_reset(){
#ifdef SMP_PMIS
smp::pmis_session.reset();
#endif
}
extern "C" void simple_pmis_complexity(double*out){out[0]=out[1]=0;
#ifdef SMP_PMIS
if(smp::pmis_session){auto&m=*smp::pmis_session->mg;double nz=m.fine.val.n,n=m.fine.n;out[0]=nz;out[1]=n;for(auto&l:m.L){out[0]+=l->val.n;out[1]+=l->n;}out[0]/=nz;out[1]/=n;}
#endif
}

#include "nodal_blocks.hpp"
extern "C" int simple_nodal_inverse(int n,const double* h,double* out,double* stats,char* msg,int cap){try{smp::nodal_inverse_bridge(n,h,out,stats);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

#include "g4b_ops.hpp"
extern "C" int simple_g4b_reduce(smp::Desc a,int nr,const int*rows,const int*map,const int*rp,const double*bc,double*out,double*action,double*stats,char*msg,int cap){try{g4b::reduce_bridge(a,nr,rows,map,rp,bc,out,action,stats);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

#include "g4c_schur.hpp"
extern "C" int simple_g4c_solve(const smp::Desc*m,const smp::LevelDesc*l,int nl,const int*off,int nc,const int*ids,const double*diag,const double*H,const double*f,const double*g,double*u,double*p,smp::Params par,smp::Result*out,int*done,const double*refS,const double*refInv,const int*cs,int ncs,const int*er,char*msg,int cap){try{smp::SchurInput in{H,refS,refInv,cs,ncs,er,smp::g4c_prepare};smp::solve(m,l,nl,off,nc,ids,diag,nullptr,f,g,u,p,par,out,done,&in);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" void simple_g4c_profile(double*out){std::copy_n(smp::g4c_profile,8,out);}

extern "C" int simple_g4c2_solve(const smp::Desc*m,const smp::LevelDesc*l,int nl,const int*off,int nc,const int*ids,const double*diag,const double*H,const double*f,const double*g,double*u,double*p,smp::Params par,smp::Result*out,int*done,const double*refS,const double*refInv,const int*cs,int ncs,const int*er,const smp::DeviceFlow*dev,char*msg,int cap){try{if(!dev||dev->nv!=m[0].n||dev->np!=m[4].n||dev->az!=m[0].nnz||dev->dz!=m[2].nnz||dev->gz!=m[3].nnz||dev->cz!=m[4].nnz)throw std::runtime_error("G4C2 missing or mismatched device handoff");
#ifdef __CUDACC__
int device;ck(cudaGetDevice(&device));if(device!=dev->device)throw std::runtime_error("G4C2 device changed during handoff");
#endif
smp::SchurInput in{nullptr,refS,refInv,cs,ncs,er,smp::g4c_prepare};smp::solve(m,l,nl,off,nc,ids,diag,nullptr,f,g,u,p,par,out,done,&in,dev);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

extern "C" int simple_perf4_config(int enabled){smp::perf4_simple_space.reset();smp::perf4_simple_enabled=bool(enabled);return 0;}
extern "C" double simple_perf4_bytes(){return double(smp::live_bytes);}


#include "perf5_abi.hpp"
namespace smp {
#ifdef __CUDACC__
#define P5K __global__
#define P5LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define P5RUN(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
#else
#define P5K inline
#define P5LOOP(n) for(int i=0;i<(n);++i)
#define P5RUN(k,n,...) do{if((n)>0)k(n,__VA_ARGS__);}while(0)
#endif
inline View<double> p5view(P5CSR a){return {a.n,a.r,a.c,a.v};}
P5K void p5_gather_u_f(int n,const int* ids,const double*u,const double*f,double*U,double*F){P5LOOP(n){U[i]=u[ids[i]];F[i]=f[ids[i]]-F[i];}}
P5K void p5_negate(int n,double*x){P5LOOP(n)x[i]=-x[i];}
P5K void p5_extract(int n,const int*ids,const double*a,double*di,double*iv){P5LOOP(n){for(int j=0;j<9;j++)iv[9*i+j]=a[ids[9*i+j]];for(int j=0;j<3;j++)di[j*n+i]=iv[9*i+4*j];}}
P5K void p5_relax_u(int n,const int*ids,const double*y,double*x,double*d,double alpha){P5LOOP(n){int j=ids[i];double z=y[i]-x[j];d[i]=z;x[j]+=alpha*z;}}
P5K void p5_relax_p(int n,const double*y,double*x,double*d,double alpha){P5LOOP(n){double z=y[i]-x[i];d[i]=z;x[i]+=alpha*z;}}
inline std::vector<int> p5_nodal_slots(Desc a){
 if(a.n<=0||a.n%3||a.m!=a.n)throw std::runtime_error("PERF5 invalid coupled A");int n=a.n/3;std::vector<int> s(9*n);
 for(int i=0;i<n;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++){int r=j*n+i,c=k*n+i;auto p=std::lower_bound(a.c+a.r[r],a.c+a.r[r+1],c);if(p==a.c+a.r[r+1]||*p!=c)throw std::runtime_error("PERF5 missing nodal entry");s[9*i+3*j+k]=int(p-a.c);}
 return s;
}
inline bool p8has(char c){const char* a=std::getenv("NODALS_P8");return a && std::strchr(a,c);}
inline std::vector<int> p8read(const int* x,int n){
 std::vector<int> h(n);
#ifdef __CUDACC__
 if(n)ck(cudaMemcpy(h.data(),x,sizeof(int)*size_t(n),cudaMemcpyDeviceToHost));
#else
 std::copy(x,x+n,h.begin());
#endif
 return h;
}
P5K void gather8(int n,const int*pos,const double*src,double*dst){
 P5LOOP(n)dst[i]=src[pos[i]];
}
P5K void rhs8(int n,const int*rp,const int*idx,const double*val,const double*x,double*y){
 P5LOOP(n){double s=0;for(int j=rp[i];j<rp[i+1];++j)s=g4b::madd(s,x[idx[j]],val[j]);y[i]=s;}
}
struct Reduction8 {
 Buf<int> src{0},rp{0},idx{0};Buf<double> val{0};
 void init(P5CSR a,Desc red,const int*rows,const int*map,const double*bc){
  auto r=p8read(a.r,a.n+1),c=p8read(a.c,a.nnz);
  std::vector<int> si,off{0},ii;std::vector<double> vv;si.reserve(red.nnz);
  for(int i=0;i<red.n;i++){
   int row=rows?rows[i]:i;
   for(int j=r[row];j<r[row+1];j++){
    int col=c[j],k=map?map[col]:col;
    if(k>=0){
     if(si.size()>=size_t(red.nnz)||red.c[si.size()]!=k)throw std::runtime_error("P8 source column mismatch");
     si.push_back(j);
    }else if(bc && bc[col]!=0){ii.push_back(p8has('E')?red.nnz+int(ii.size()):j);vv.push_back(bc[col]);}
   }
   if(int(si.size())!=red.r[i+1])throw std::runtime_error("P8 source row mismatch");
   off.push_back(int(ii.size()));
  }
  if(p8has('E'))packed=int(si.size());else src=Buf<int>(si.size(),si.data());
  if(bc){rp=Buf<int>(off.size(),off.data());idx=Buf<int>(ii.size(),ii.data());val=Buf<double>(vv.size(),vv.data());}
 }
 int packed=0;
 void run(const double*x,double*y,double*z){
  if(packed){P5RUN(assign<double>,packed,y,x);}
  P5RUN(gather8,src.n,src.p,x,y);
  if(z){int nr=rp.n-1;P5RUN(rhs8,nr,rp.p,idx.p,val.p,x,z);}
 }
};
// One entry per node in the first third of each component-major B row.
// Store Q * b_j in the same three component stripes as B.
P5K void qb8(int n,const int*owner,const int*r,const int*c,const double*b,const double*q,double*out){
 P5LOOP(n){int j=owner[i],d=r[j]+(i-r[j]/3),nj=(r[j+1]-r[j])/3;
  const double*h=q+9*c[d];
  for(int u=0;u<3;u++){double v=0;for(int t=0;t<3;t++)v+=h[3*u+t]*b[d+t*nj];out[d+u*nj]=v;}
 }
}
template<bool pre> P5K void schur8(int n,const int*er,const int*col,const int*br,const int*bc,const double*b,const double*q,double*s,const int*off,const unsigned short*ij,const double*qb){
 P5LOOP(n){
  int l=er[i],j=col[i];if(l>j){int tmp=l;l=j;j=tmp;}
  int ni=(br[l+1]-br[l])/3,nj=(br[j+1]-br[j])/3;double v=s[i];
  for(int k=off[i];k<off[i+1];k++){
   unsigned p=ij[k];int a=br[l]+int(p&255),d=br[j]+int(p>>8);
   double z=0;
   for(int u=0;u<3;u++){
    double w=0;
    if(pre)w=qb[d+u*nj];
    else for(int t=0;t<3;t++)w+=q[9*bc[a]+3*u+t]*b[d+t*nj];
    z+=b[a+u*ni]*w;
   }
   v+=z;
  }
  s[i]=v;
 }
}
struct Plan8 {
 bool useA=p8has('A')||p8has('E'),useB=p8has('B'),useC=p8has('C');
 Reduction8 a,d,g;
 Buf<int> offsets{0},owner{0};Buf<unsigned short> pairs{0};Buf<double> qb{0};
 void init(const P5Flow&v,const Desc*m,const int*uf,const int*fm,const double*bc){
  auto begin=Clock::now();auto bytes=live_bytes;
  if(useA){a.init(v.a,m[0],uf,fm,bc);d.init(v.d,m[2],nullptr,fm,bc);g.init(v.g,m[3],uf,nullptr,nullptr);}
  if(useC&&!useB)throw std::runtime_error("P8C requires P8B");
  if(useB){
   auto b=m[1],s=m[6];std::vector<int> o(s.nnz+1),own(b.nnz/3);
   std::vector<unsigned short> p;p.reserve(size_t(s.nnz)*4);
   for(int i=0;i<b.n;i++){
    int width=b.r[i+1]-b.r[i],n=width/3;
    if(width%3||n>256)throw std::runtime_error("P8 unsupported B row width");
    for(int t=0;t<n;t++){
     int a0=b.r[i]+t;own[b.r[i]/3+t]=i;
     for(int u=1;u<3;u++)if(b.c[a0+u*n]!=b.c[a0]+u*(b.m/3))throw std::runtime_error("P8 B component layout mismatch");
    }
   }
   for(int i=0;i<s.n;i++)for(int k=s.r[i];k<s.r[i+1];k++){
    int l=std::min(i,s.c[k]),j=std::max(i,s.c[k]);
    int x=b.r[l],y=b.r[j],xe=x+(b.r[l+1]-x)/3,ye=y+(b.r[j+1]-y)/3;
    while(x<xe&&y<ye){
     if(b.c[x]<b.c[y]){++x;continue;}
     if(b.c[y]<b.c[x]){++y;continue;}
     if(p.size()>=INT_MAX)throw std::runtime_error("P8 match count overflow");
     p.push_back((x-b.r[l])|((y-b.r[j])<<8));++x;++y;
    }
    o[k+1]=int(p.size());
   }
   offsets=Buf<int>(o.size(),o.data());pairs=Buf<unsigned short>(p.size(),p.data());
   if(useC){owner=Buf<int>(own.size(),own.data());qb=Buf<double>(b.nnz);}
  }
  sync();printf("PERF8_PLAN A=%d B=%d C=%d matches=%d bytes=%llu setup_s=%.7f\n",int(useA),int(useB),int(useC),pairs.n,(unsigned long long)(live_bytes-bytes),elapsed(begin));fflush(stdout);
 }
 void schur(Perf4SimpleSpace&w,const int*er){
  auto&b=w.B;auto&s=w.S;auto q=w.iv.p+9*w.n;
  if(useC){P5RUN(qb8,owner.n,owner.p,b.r.p,b.c.p,b.v.p,q,qb.p);}
  if(useC){P5RUN(schur8<true>,s.v.n,er,s.c.p,b.r.p,b.c.p,b.v.p,q,s.v.p,offsets.p,pairs.p,qb.p);}
  else {P5RUN(schur8<false>,s.v.n,er,s.c.p,b.r.p,b.c.p,b.v.p,q,s.v.p,offsets.p,pairs.p,qb.p);}
 }
};

struct P5Plan {
 Plan8 opt;
 int full,nv,np;double bc2=0;Buf<int> free,map,cs,er,ns,bad;Buf<double> bc;
 P5Plan(const Desc*m,int full_,const int*uf,const int*fm,const double*b,const int*cs_,int nc,const int*er_,const std::vector<int>&ns_):
 full(full_),nv(m[0].n),np(m[4].n),free(nv,uf),map(full,fm),cs(nc,cs_),er(m[6].nnz,er_),ns(ns_.size(),ns_.data()),bad(1),bc(full,b){
  if(full!=3*np||nv%3||nc!=m[4].nnz)throw std::runtime_error("PERF5 fixed plan dimensions");for(int i=0;i<full;i++){if(fm[i]<0)bc2+=b[i]*b[i];else if(fm[i]>=nv||uf[fm[i]]!=i||b[i]!=0)throw std::runtime_error("PERF5 invalid fixed map/BC");}
 }
};
static std::unique_ptr<P5Plan> p5plan;
inline void p5_check(const P5Flow&v){
 if(!p5plan||!perf4_simple_space)throw std::runtime_error("PERF5 missing plan");auto&q=*p5plan;auto&w=*perf4_simple_space;
 if(!v.u||!v.f||v.a.n!=q.full||v.a.m!=q.full||v.d.n!=q.np||v.d.m!=q.full||v.g.n!=q.full||v.g.m!=q.np||v.c.n!=q.np||v.c.m!=q.np||v.c.nnz!=w.C.v.n)throw std::runtime_error("PERF5 incompatible full device view");
#ifdef __CUDACC__
 int d;ck(cudaGetDevice(&d));if(d!=v.device)throw std::runtime_error("PERF5 CUDA device mismatch");
#endif
}
inline void p5_prepare(const P5Flow&v,const double*p,double*norms,double*stats){
 p5_check(v);reset_profile();auto&q=*p5plan;auto&w=*perf4_simple_space;std::fill_n(stats,6,0.);auto t=Clock::now();q.bad.set(nullptr);
 if(q.opt.useA){
 q.opt.a.run(v.a.v,w.A.v.p,w.F.p);
 q.opt.d.run(v.d.v,w.D.v.p,w.H.p);
 q.opt.g.run(v.g.v,w.G.v.p,nullptr);
 }else{
 g4b::launch_reduce(w.nv,p5view(v.a),q.free.p,q.map.p,w.A.r.p,w.A.v.p,q.bc.p,w.F.p,q.bad.p);
 g4b::launch_reduce(w.np,p5view(v.d),nullptr,q.map.p,w.D.r.p,w.D.v.p,q.bc.p,w.H.p,q.bad.p);
 g4b::launch_reduce(w.nv,p5view(v.g),q.free.p,nullptr,w.G.r.p,w.G.v.p,nullptr,nullptr,q.bad.p);
 }
 P5RUN(assign<double>,w.C.v.n,w.C.v.p,v.c.v);P5RUN(p5_gather_u_f,w.nv,q.free.p,v.u,v.f,w.U.p,w.F.p);P5RUN(p5_negate,w.np,w.H.p);
 if(v.p){P5RUN(assign<double>,w.np,w.P.p,v.p);}else{if(!p)throw std::runtime_error("PERF5 missing host pressure");w.P.set(p);}
 int bad=0;q.bad.get(&bad);if(bad)throw std::runtime_error("PERF5 reduced row mismatch");sync();stats[0]=elapsed(t);t=Clock::now();
 P5RUN(p5_extract,w.n,q.ns.p,w.A.v.p,w.di.p,w.iv.p);int sentinel=INT_MAX;q.bad.set(&sentinel);launch_nodal_inverse(w.n,w.iv.p,w.iv.p,w.iv.p+9*w.n,q.bad.p);q.bad.get(&bad);if(bad!=INT_MAX)throw std::runtime_error("PERF5 nodal inverse failure "+std::to_string(bad));sync();stats[1]=elapsed(t);t=Clock::now();
 w.S.v.set(nullptr);P5RUN(g4c_scatter,w.C.v.n,q.cs.p,w.C.v.p,w.S.v.p);if(q.opt.useB)q.opt.schur(w,q.er.p);else P5RUN(g4c_horizontal_schur,w.S.v.n,q.er.p,w.S.c.p,w.B.r.p,w.B.c.p,w.B.v.p,w.iv.p+9*w.n,w.S.v.p);sync();stats[2]=elapsed(t);t=Clock::now();
 P5RUN(assign<double>,w.nv,w.rr.p,w.F.p);P5RUN(mv<double>,w.nv,w.A.view(),w.U.p,w.rr.p,-1.,1.);P5RUN(mv<double>,w.nv,w.G.view(),w.P.p,w.rr.p,-1.,1.);norms[0]=norm(w.nv,w.rr.p,w.sum);
 P5RUN(mv<double>,w.np,w.D.view(),w.U.p,w.r.p,1.,0.);P5RUN(mv<double>,w.np,w.C.view(),w.P.p,w.r.p,-1.,1.);P5RUN(axpy<double>,w.np,w.r.p,w.H.p,-1.);norms[1]=norm(w.np,w.r.p,w.sum);
 if(!std::isfinite(norms[0]+norms[1]))throw std::runtime_error("PERF5 nonfinite residual");stats[3]=elapsed(t);stats[4]=double(peak_bytes);stats[5]=v.p?0.:8.*w.np;
}
inline double p5_compare(Buf<double>&b,const double*ref){if(!ref)throw std::runtime_error("PERF5 missing audit reference");std::vector<double> v(b.n);b.get(v.data());long double a=0,z=0;for(int i=0;i<b.n;i++){long double d=static_cast<long double>(v[i])-ref[i];a+=d*d;z+=static_cast<long double>(ref[i])*ref[i];}return sqrt(double(a/std::max(z,1e-60L)));}
inline double p5_relax(const P5Flow&v,double alpha){p5_check(v);if(!v.p)throw std::runtime_error("PERF5 missing resident pressure");auto&q=*p5plan;auto&w=*perf4_simple_space;
 P5RUN(p5_relax_u,w.nv,q.free.p,w.U.p,v.u,w.rr.p,alpha);P5RUN(p5_relax_p,w.np,w.P.p,v.p,w.r.p,alpha);
 double a=inner(w.nv,w.rr.p,w.rr.p,w.sum)+inner(w.np,w.r.p,w.r.p,w.sum),b=q.bc2+inner(w.nv,w.U.p,w.U.p,w.sum)+inner(w.np,w.P.p,w.P.p,w.sum);double c=sqrt(a)/std::max(sqrt(b),1e-30);if(!std::isfinite(c))throw std::runtime_error("PERF5 nonfinite flow update");return c;
}
#undef P5K
#undef P5LOOP
#undef P5RUN
}
extern "C" int simple_perf5_audit(const P5Flow*v,const smp::Desc*m,const int*off,int colors,const int*ids,const double*diag,const double*inv,const double*f,const double*g,const double*u,const double*p,int full,const int*uf,const int*fm,const double*bc,const int*cs,int nc,const int*er,double*norms,double*errors,char*msg,int cap){try{
 if(!v||!m||!off||colors<=0||off[colors]!=m[0].n/3)throw std::runtime_error("PERF5 invalid audit args");
 if(!smp::perf4_simple_space)smp::perf4_simple_space=std::make_unique<smp::Perf4SimpleSpace>(m,ids,diag,inv,f,g,u,p);
 if(!smp::p5plan){smp::p5plan=std::make_unique<smp::P5Plan>(m,full,uf,fm,bc,cs,nc,er,smp::p5_nodal_slots(m[0]));smp::p5plan->opt.init(*v,m,uf,fm,bc);}
 double stats[6];smp::p5_prepare(*v,p,norms,stats);auto&w=*smp::perf4_simple_space;
 smp::Buf<double>*b[11]={&w.A.v,&w.D.v,&w.G.v,&w.C.v,&w.S.v,&w.di,&w.iv,&w.F,&w.H,&w.U,&w.P};const double*r[11]={m[0].v,m[2].v,m[3].v,m[4].v,m[6].v,diag,inv,f,g,u,p};
 for(int i=0;i<11;i++){errors[i]=smp::p5_compare(*b[i],r[i]);if(!std::isfinite(errors[i])||errors[i]>1e-10)throw std::runtime_error("PERF5 frozen handoff audit failed index "+std::to_string(i)+" rel "+std::to_string(errors[i]));}return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int simple_perf5_prepare(const P5Flow*v,const double*p,double*norms,double*stats,char*msg,int cap){try{if(!v)throw std::runtime_error("PERF5 missing view");smp::p5_prepare(*v,p,norms,stats);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int simple_perf5_solve(const P5Flow*v,const smp::Desc*m,const int*off,int colors,const int*ids,double*u,double*p,smp::Params par,smp::Result*out,int*done,int resident,double alpha,double*change,double*traffic,char*msg,int cap){try{
 if(!v||!m||!smp::p5plan||!smp::perf4_simple_space)throw std::runtime_error("PERF5 missing prepared system");smp::perf5_prepared=true;smp::perf5_skip_readback=bool(resident);
 try{smp::solve_perf4(m,nullptr,0,off,colors,ids,nullptr,nullptr,nullptr,nullptr,u,p,par,out,done);}catch(...){smp::perf5_prepared=false;smp::perf5_skip_readback=false;throw;}
 smp::perf5_prepared=false;smp::perf5_skip_readback=false;traffic[0]=smp::g4c_profile[4];traffic[1]=smp::g4c_profile[6];*change=resident?smp::p5_relax(*v,alpha):0.;return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" void simple_perf5_reset(){smp::p5plan.reset();}


extern "C" int simple_perf6_config(int cap,char*msg,int size){
 try{smp::p6trace.configure(cap);return 0;}
 catch(const std::exception&e){snprintf(msg,size,"%s",e.what());return 1;}}
extern "C" int simple_perf6_read(double*out,int len,char*msg,int size){
 try{smp::p6trace.collect(out,len);return 0;}
 catch(const std::exception&e){snprintf(msg,size,"%s",e.what());return 1;}}
