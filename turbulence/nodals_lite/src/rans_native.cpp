#include <climits>
#include "simple_native.hpp"
#include "g4b_ops.hpp"
namespace rn {
using namespace tet;
using smp::Buf;
#ifdef __CUDACC__
#define RD __host__ __device__ inline
#define RK __global__
#define RLOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define RR(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);::ck(cudaGetLastError());}}while(0)
#else
#define RD inline
#define RK inline
#if defined(NODALS_CPU_OMP_SCALAR) && defined(NODALS_CPU_OMP_FLOW) && defined(_OPENMP) && !defined(__CUDACC__)
// Scalar element kernels use M1 atomic scatter and thread-local element work.
// Each vector/gather kernel has disjoint output indices. Small loops stay serial.
#define RLOOP(n) _Pragma("omp parallel for schedule(static) if((n)>=2048)") for(int i=0;i<(n);i++)
#else
#define RLOOP(n) for(int i=0;i<(n);i++)
#endif
#define RR(k,n,...) k(n,__VA_ARGS__)
#endif
struct ScalarRequest {Request r; const double* tau,*dist; CSR M; double* rhs,*num,*den; int mode,light; const int* dist_offsets;};
RD void element(ScalarRequest s,int e){auto r=s.r;Work w;if(!load(r,e,w)){fail(r.err);return;}double a[16]={},b[4]={},num[4]={},den[4]={};if(s.mode==3){for(int j=0;j<4;j++)for(int l=0;l<4;l++)scatter(s.M,w.pn[j],w.pn[l],w.g.vol*r.p.nu*dot(w.g.g[j],w.g.g[l]),r.err);return;}bool light=(s.light==1||s.light==3)&&!(r.p.bf&&w.nf);for(int q=0;q<(light?4:27);q++){double N[4],wt;if(light)rule_light(q,N,wt);else rule(q,N,wt,r.p.formulation);wt*=w.g.vol;Basis B[12];basis(w.g,w.f,r.p.bf?w.nf:0,N,B);V u{},gk{},gt{},gw{},pos{};double gu[3][3]={},k=0,tau=0;for(int j=0;j<4;j++){int node=w.pn[j];k+=N[j]*w.k[j];tau+=N[j]*s.tau[node];for(int d=0;d<3;d++){gk[d]+=w.k[j]*w.g.g[j][d];gt[d]+=s.tau[node]*w.g.g[j][d];pos[d]+=N[j]*r.points[node][d];}}for(int j=0;j<12;j++)for(int d=0;d<3;d++){u[d]+=B[j].v[d]*w.u[j];for(int l=0;l<3;l++)gu[d][l]+=B[j].g[d][l]*w.u[j];}k=fmax(k,1e-12);tau=fmax(tau,1e-8);double om=1/tau,nu=r.p.nu,S2=0,div=0;for(int d=0;d<3;d++){gw[d]=-om*om*gt[d];div+=gu[d][d];for(int l=0;l<3;l++){double v=gu[d][l]+gu[l][d];S2+=.5*v*v;}}double dist=fmax(s.dist[(s.dist_offsets?s.dist_offsets[e]:27*e)+q],1e-8),d2=dist*dist,dk=dot(gk,gw),CD=fmax(2*.856*dk/om,1e-10),a11=sqrt(k)/(.09*om*dist),a12=500*nu/(d2*om),a13=4*.856*k/(CD*d2),a1=fmin(fmin(fmax(a11,a12),a13),10.),a2=fmin(fmax(2*a11,a12),10.),F1=tanh(a1*a1*a1*a1),F2=tanh(a2*a2),sk=.85*F1+1-F1,sw=.5*F1+.856*(1-F1),beta=.075*F1+.0828*(1-F1),gamma=5./9*F1+.44*(1-F1),nt=.31*k/fmax(.31*om,sqrt(S2)*F2),pm=fmax(0.,S2-2./3*div*div),pk=fmin(nt*pm,.9*k*om),op=gamma*(nt>1e-12*nu?pk/fmax(nt,1e-20):pm),cross=2*.856*(1-F1)*dk/om,D=nu+sw*nt,react=2*D*dot(gw,gw)*tau*tau+(op+fmax(cross,0.))*tau,src=beta+fmax(-cross,0.)*tau*tau;if(s.mode==0){D=nu+sk*nt;react=.09*om;src=pk;}if(!std::isfinite(nt+react+src)||!(D>0)){fail(r.err);return;}if(s.mode==2){for(int j=0;j<4;j++){num[j]+=wt*N[j]*nt;den[j]+=wt*N[j];}continue;}double tm=scalar_tau(u,w.g,D,react,r.p.formulation),adv[4];for(int j=0;j<4;j++)adv[j]=dot(u,w.g.g[j]);for(int j=0;j<4;j++){double test=N[j]+tm*adv[j];b[j]+=wt*test*src;for(int l=0;l<4;l++)a[4*j+l]+=wt*((D-(s.light?nu:0.))*dot(w.g.g[j],w.g.g[l])+test*(adv[l]+react*N[l]));}}
for(int j=0;j<4;j++){int row=w.pn[j];if(s.mode==2){add(s.num+row,num[j]);add(s.den+row,den[j]);}else{add(s.rhs+row,b[j]);for(int l=0;l<4;l++)scatter(s.M,row,w.pn[l],a[4*j+l],r.err);}}}
#ifdef NODALS_SCALAR_DIRECT
// The MPI worker specializes the equation and provides prechecked, row-local
// scatter offsets. Other callers retain the original generic CSR path.
template<int Group=-1,int FixedMode=-1>
RD void element_direct(ScalarRequest s,int e,const int* slots=nullptr,int owned=0){
if(FixedMode>=0)s.mode=FixedMode;
auto r=s.r;Work w;if(!load(r,e,w)){fail(r.err);return;}double a[16]={},b[4]={};
const int nf=Group==0?0:(r.p.bf?w.nf:0);
const bool light=Group==0?true:(Group==1?false:((s.light==1||s.light==3)&&!nf));
const bool bubble=Group==0?false:(Group==1?true:nf!=0);
// All dynamic quantities below are recomputed from the current fields on EACH scalar pass.
V gk{},gt{};double gu0[3][3]={},gg[4][4],amp[4]={};
for(int j=0;j<4;j++){
 const double tj=s.tau[w.pn[j]];
 for(int d=0;d<3;d++){
  gk[d]+=w.k[j]*w.g.g[j][d];gt[d]+=tj*w.g.g[j][d];
  for(int l=0;l<3;l++)gu0[d][l]+=w.u[4*d+j]*w.g.g[j][l];
 }
 for(int l=0;l<4;l++)gg[j][l]=dot(w.g.g[j],w.g.g[l]);
}
for(int f=0;f<nf;f++){
 const auto& F=w.f[f];
 for(int j=0;j<3;j++)for(int d=0;d<3;d++)amp[f]+=w.u[4*d+F.local[j]]*F.n[d];
 amp[f]*=-20./27;
}
double S20=0,div0=0;
for(int d=0;d<3;d++){div0+=gu0[d][d];for(int l=0;l<3;l++){double v=gu0[d][l]+gu0[l][d];S20+=.5*v*v;}}
const double S0=sqrt(S20),pm0=fmax(0.,S20-2./3*div0*div0);
for(int q=0;q<(light?4:27);q++){
 double N[4],wt;if(light)rule_light(q,N,wt);else rule(q,N,wt,r.p.formulation);wt*=w.g.vol;
 V u{},gw{};double gu[3][3],k=0,tau=0;
 for(int j=0;j<4;j++){
  k+=N[j]*w.k[j];tau+=N[j]*s.tau[w.pn[j]];
  for(int d=0;d<3;d++)u[d]+=N[j]*w.u[4*d+j];
 }
 if(bubble){
  for(int d=0;d<3;d++)for(int l=0;l<3;l++)gu[d][l]=gu0[d][l];
  for(int f=0;f<nf;f++){
   const auto& F=w.f[f];const int i=F.local[0],j=F.local[1],l=F.local[2];
   const double val=27*N[i]*N[j]*N[l];V grad{};
   for(int d=0;d<3;d++){
    grad[d]+=27*N[j]*N[l]*w.g.g[i][d];
    grad[d]+=27*N[l]*N[i]*w.g.g[j][d];
    grad[d]+=27*N[i]*N[j]*w.g.g[l][d];
   }
   for(int d=0;d<3;d++){
    const double v=amp[f]*F.n[d];u[d]+=v*val;
    for(int h=0;h<3;h++)gu[d][h]+=v*grad[h];
   }
  }
 }
 k=fmax(k,1e-12);tau=fmax(tau,1e-8);double om=1/tau,nu=r.p.nu,S2=S20,div=div0;
 for(int d=0;d<3;d++)gw[d]=-om*om*gt[d];
 if(bubble){S2=0;div=0;for(int d=0;d<3;d++){div+=gu[d][d];for(int l=0;l<3;l++){double v=gu[d][l]+gu[l][d];S2+=.5*v*v;}}}double dist=fmax(s.dist[(s.dist_offsets?s.dist_offsets[e]:27*e)+q],1e-8),d2=dist*dist,dk=dot(gk,gw),CD=fmax(2*.856*dk/om,1e-10),a11=sqrt(k)/(.09*om*dist),a12=500*nu/(d2*om),a13=4*.856*k/(CD*d2),a1=fmin(fmin(fmax(a11,a12),a13),10.),a2=fmin(fmax(2*a11,a12),10.),F1=tanh(a1*a1*a1*a1),F2=tanh(a2*a2),sk=.85*F1+1-F1,sw=.5*F1+.856*(1-F1),beta=.075*F1+.0828*(1-F1),gamma=5./9*F1+.44*(1-F1),nt=.31*k/fmax(.31*om,(bubble?sqrt(S2):S0)*F2),pm=bubble?fmax(0.,S2-2./3*div*div):pm0,pk=fmin(nt*pm,.9*k*om),op=gamma*(nt>1e-12*nu?pk/fmax(nt,1e-20):pm),cross=2*.856*(1-F1)*dk/om,D=nu+sw*nt,react=2*D*dot(gw,gw)*tau*tau+(op+fmax(cross,0.))*tau,src=beta+fmax(-cross,0.)*tau*tau;if(s.mode==0){D=nu+sk*nt;react=.09*om;src=pk;}if(!std::isfinite(nt+react+src)||!(D>0)){fail(r.err);return;}double tm=scalar_tau(u,w.g,D,react,r.p.formulation),adv[4];for(int j=0;j<4;j++)adv[j]=dot(u,w.g.g[j]);for(int j=0;j<4;j++){double test=N[j]+tm*adv[j];b[j]+=wt*test*src;for(int l=0;l<4;l++)a[4*j+l]+=wt*((D-(s.light?nu:0.))*gg[j][l]+test*(adv[l]+react*N[l]));}}
for(int j=0;j<4;j++){
 int row=w.pn[j];
 if(slots && row>=owned)continue;
 add(s.rhs+row,b[j]);
 for(int l=0;l<4;l++){
  double v=a[4*j+l];
  if(!slots)scatter(s.M,row,w.pn[l],v,r.err);
  else if(!std::isfinite(v))fail(r.err);
  else add(s.M.val+s.M.row[row]+slots[4*j+l],v);
 }
}}
RK void scalar_direct_kernel(int n,ScalarRequest s){RLOOP(n)element_direct(s,i);}
RK void scalar_interior_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)element_direct<0>(s,ids[i]);}
RK void scalar_wall_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)element_direct<1>(s,ids[i]);}
#endif
RK void scalar_kernel(int n,ScalarRequest s){RLOOP(n)element(s,i);}
CSR view(smp::Mat<double>&a){return{a.n,a.m,a.r.p,a.c.p,a.v.p};}
// Host/device bridge: no external executable or repeated CUDA context startup.
void flow(int n,int ne,const Cell* c,const V*x,const double*u,const double*nut,const double*k,Params p,const smp::Desc* m,double** values,double*rhs,WallState*states,int variant=0){Buf<Cell> cells(ne,c);Buf<V> points(n,x);Buf<double> U(3*n,u),N(n,nut),K(n,k),F(3*n);Buf<WallState> W(4*ne);Buf<int> err(1);smp::Mat<double>A(m[0]),B(m[1]),D(m[2]),G(m[3]),C(m[4]);Request r{ne,n,cells.p,points.p,U.p,N.p,K.p,p,view(A),view(B),view(D),view(G),view(C),F.p,W.p,err.p,variant};
#ifdef __CUDACC__
::ck(assemble_cuda(r));
#else
assemble_cpu(r);
#endif
int bad;err.get(&bad);if(bad)throw std::runtime_error("flow assembly failed");A.v.get(values[0]);B.v.get(values[1]);D.v.get(values[2]);G.v.get(values[3]);C.v.get(values[4]);F.get(rhs);W.get(states);}
static double scalar_profile[3]={};
static double scalar_split_profile[2]={};
#include "nut_projection.hpp"
void scalar(int n,int ne,const Cell*c,const V*x,const double*u,const double*k,const double*tau,const double*dist,Params p,smp::Desc m,int mode,double* val,double* rhs,double*num,double*den,int light=0,const int* offsets=nullptr,int ndist=0,std::unique_ptr<smp::Mat<double>>* retained=nullptr,Buf<double>* retained_rhs=nullptr,const int* groups=nullptr,int nbulk=0){scalar_split_profile[0]=scalar_split_profile[1]=0;auto begin=smp::Clock::now();Buf<Cell> cells(ne,c);Buf<V> points(n,x);Buf<double> U(3*n,u),K(n,k),T(n,tau),Dist(offsets?ndist:27*ne,dist),N(n),F(n),Num(n),Den(n);Buf<int> err(1),Off(offsets?ne+1:0,offsets);Buf<int> ids(groups?ne:0,groups);smp::Mat<double>M(m);Request r{};r.ne=ne;r.np=n;r.cells=cells.p;r.points=points.p;r.u=U.p;r.nut=N.p;r.k=K.p;r.p=p;r.err=err.p;ScalarRequest s{r,T.p,Dist.p,view(M),F.p,Num.p,Den.p,mode,light,Off.p};sync();scalar_profile[0]=smp::elapsed(begin);begin=smp::Clock::now();
#ifdef NODALS_SCALAR_DIRECT
if(groups){
 if((mode!=0&&mode!=1)||!p.bf||(light!=1&&light!=3)||nbulk<0||nbulk>ne)throw std::runtime_error("invalid scalar split configuration");
 auto t=smp::Clock::now();if(nbulk){RR(scalar_interior_kernel,nbulk,s,ids.p);sync();}scalar_split_profile[0]=nbulk?smp::elapsed(t):0.;
 t=smp::Clock::now();if(ne>nbulk){RR(scalar_wall_kernel,ne-nbulk,s,ids.p+nbulk);sync();}scalar_split_profile[1]=ne>nbulk?smp::elapsed(t):0.;
}else if(mode==0||mode==1){RR(scalar_direct_kernel,ne,s);}else{RR(scalar_kernel,ne,s);}
#else
RR(scalar_kernel,ne,s);
#endif
int bad;err.get(&bad);scalar_profile[1]=smp::elapsed(begin);begin=smp::Clock::now();if(bad)throw std::runtime_error("SST scalar assembly failed");if(mode==2){Num.get(num);Den.get(den);}else if(retained){*retained=std::make_unique<smp::Mat<double>>(std::move(M));*retained_rhs=std::move(F);}else{M.v.get(val);F.get(rhs);}scalar_profile[2]=smp::elapsed(begin);}
RK void divdiag(int n,double*y,const double*x,const double*d){RLOOP(n)y[i]=x[i]/d[i];}
RK void bic_p(int n,double*p,const double*r,const double*v,double beta,double omega){RLOOP(n)p[i]=r[i]+beta*(p[i]-omega*v[i]);}
void bic_device(smp::View<double>A,const double*D,const double*B,double*X,double tol,int cap,int*it,double*rel){int n=A.n;Buf<double>r(n),rhat(n),p(n),v(n),s(n),t(n),ph(n),sh(n),sum(1);RR(smp::assign<double>,n,r.p,B);RR(smp::mv<double>,n,A,X,r.p,-1.,1.);RR(smp::assign<double>,n,rhat.p,r.p);double bn=smp::norm(n,r.p,sum),rho0=1,alpha=1,omega=1;*it=0;*rel=bn?1.:0.;while(*it<cap&&*rel>tol){double rho=smp::inner(n,rhat.p,r.p,sum);if(!std::isfinite(rho)||fabs(rho)<1e-300)break;RR(bic_p,n,p.p,r.p,v.p,(*it?rho/rho0*alpha/omega:0.),omega);RR(divdiag,n,ph.p,p.p,D);RR(smp::mv<double>,n,A,ph.p,v.p,1.,0.);double den=smp::inner(n,rhat.p,v.p,sum);if(fabs(den)<1e-300)break;alpha=rho/den;RR(smp::assign<double>,n,s.p,r.p);RR(smp::axpy<double>,n,s.p,v.p,-alpha);RR(smp::axpy<double>,n,X,ph.p,alpha);++*it;if(smp::norm(n,s.p,sum)<=tol*bn)break;RR(divdiag,n,sh.p,s.p,D);RR(smp::mv<double>,n,A,sh.p,t.p,1.,0.);double tt=smp::inner(n,t.p,t.p,sum);if(tt<1e-300)break;omega=smp::inner(n,t.p,s.p,sum)/tt;if(!std::isfinite(omega)||fabs(omega)<1e-300)break;RR(smp::axpy<double>,n,X,sh.p,omega);RR(smp::assign<double>,n,r.p,s.p);RR(smp::axpy<double>,n,r.p,t.p,-omega);*rel=smp::norm(n,r.p,sum)/bn;rho0=rho;}RR(smp::assign<double>,n,r.p,B);RR(smp::mv<double>,n,A,X,r.p,-1.,1.);*rel=bn?smp::norm(n,r.p,sum)/bn:0.;if(!std::isfinite(*rel))throw std::runtime_error("scalar nonfinite residual");}
void bic(smp::Desc d,const double*diag,const double*rhs,double*x,double tol,int cap,int*it,double*rel){int n=d.n;smp::Mat<double>A(d);Buf<double>X(n,x),B(n,rhs),D(n,diag);bic_device(A.view(),D.p,B.p,X.p,tol,cap,it,rel);X.get(x);}
}
extern "C" int rans_flow(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*nut,const double*k,tet::Params p,const smp::Desc*m,double**v,double*rhs,tet::WallState*w,char*msg,int cap){try{smp::reset_profile();rn::flow(n,ne,c,x,u,nut,k,p,m,v,rhs,w);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_scalar(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*k,const double*tau,const double*dist,tet::Params p,smp::Desc m,int mode,double*v,double*rhs,double*num,double*den,char*msg,int cap){try{smp::reset_profile();rn::scalar(n,ne,c,x,u,k,tau,dist,p,m,mode,v,rhs,num,den);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_bic(smp::Desc m,const double*d,const double*b,double*x,double tol,int cap,int*it,double*rel,char*msg,int sz){try{smp::reset_profile();rn::bic(m,d,b,x,tol,cap,it,rel);return 0;}catch(const std::exception&e){snprintf(msg,sz,"%s",e.what());return 1;}}
extern "C" int rans_is_cuda(){
#ifdef __CUDACC__
return 1;
#else
return 0;
#endif
}

extern "C" double rans_peak_bytes(){return double(smp::peak_bytes);}

extern "C" int rans_flow_variant(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*nut,const double*k,tet::Params p,const smp::Desc*m,double**v,double*rhs,tet::WallState*w,int variant,char*msg,int cap){try{smp::reset_profile();rn::flow(n,ne,c,x,u,nut,k,p,m,v,rhs,w,variant);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_scalar_variant(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*k,const double*tau,const double*dist,tet::Params p,smp::Desc m,int mode,double*v,double*rhs,double*num,double*den,int light,char*msg,int cap){try{smp::reset_profile();rn::scalar(n,ne,c,x,u,k,tau,dist,p,m,mode,v,rhs,num,den,light);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
namespace gal {
#ifdef __CUDACC__
__global__ void product(int n,tet::CSR a,tet::CSR b,tet::CSR c,int*err){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
#else
inline void product(int n,tet::CSR a,tet::CSR b,tet::CSR c,int*err){
#if defined(NODALS_CPU_OMP_LINEAR) && defined(_OPENMP) && !defined(__CUDACC__)
 #pragma omp parallel for schedule(static) if(n>=2048)
#endif
for(int i=0;i<n;i++){
#endif
 for(int k=a.row[i];k<a.row[i+1];k++){int j=a.col[k];double v=a.val[k];if(v==0)continue;for(int l=b.row[j];l<b.row[j+1];l++){int t=tet::lookup(c,i,b.col[l]);if(t<0){tet::fail(err);continue;}c.val[t]+=v*b.val[l];}}
#ifndef __CUDACC__
 }
#endif
}
}
extern "C" int galerkin_product(smp::Desc a,smp::Desc b,smp::Desc c,double*out,char*msg,int cap){try{smp::reset_profile();smp::Mat<double>A(a),B(b),C(c);smp::Buf<int>err(1);
#ifdef __CUDACC__
 if(a.n)gal::product<<<(a.n+127)/128,128>>>(a.n,rn::view(A),rn::view(B),rn::view(C),err.p);::ck(cudaGetLastError());
#else
 gal::product(a.n,rn::view(A),rn::view(B),rn::view(C),err.p);
#endif
 int bad;err.get(&bad);if(bad)throw std::runtime_error("Galerkin symbolic pattern incomplete");C.v.get(out);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
// M6DE: per-process flow assembly session. Fixed geometry/CSR and scratch
// remain allocated; only fields and output values change. Static row passes
// use temporary workspaces, so compact mode never allocates all nine A blocks.
namespace rn {
inline std::vector<int> offsets(const Cell*c,int ne){std::vector<int> a(ne+1);for(int e=0;e<ne;e++){int n=0;for(int f=0;f<4;f++)n+=bool(c[e].mask&(1<<f));a[e+1]=a[e]+n;}return a;}
struct CellGroups {std::vector<int> bulk,wall;CellGroups(const Cell*c,int ne,bool active){if(active)for(int e=0;e<ne;e++)(c[e].mask?wall:bulk).push_back(e);}};
#include "g4c2_flow.hpp"
struct FlowSpace {
 int n,ne,compact,variant0,fast0;std::vector<int> off;CellGroups groups;Buf<int> bulkids,wallids;
 Buf<Cell> cells;Buf<V> points;Buf<double> U,N,K,F,nb;Buf<WallState> W;Buf<int> err,wo;
 smp::Mat<double> A,B,D,G,C;
 FlowSpace(int n_,int ne_,const Cell*c,const V*x,const smp::Desc*m,int mode,int variant,int fast):n(n_),ne(ne_),compact(mode),variant0(variant),fast0(fast),off(offsets(c,ne_)),groups(c,ne_,fast>=2&&variant==1),bulkids(groups.bulk.size(),groups.bulk.data()),wallids(groups.wall.size(),groups.wall.data()),cells(ne,c),points(n,x),U(3*n),N(n),K(n),F(3*n),nb(mode==1?9*n:0),W(variant==2?0:off.back()),err(1),wo(ne+1,off.data()),A(m[0]),B(m[1]),D(m[2]),G(m[3]),C(m[4]){}
 void run(const double*u,const double*nut,const double*k,Params p,double** values,double*rhs,WallState*states,int variant,int rowcomp,int fast,double*nodal,double*times,const smp::Desc*fixed=nullptr,const double*snb=nullptr,double*gstats=nullptr,int nf=0,const int*free=nullptr,const int*map=nullptr,const double*bc=nullptr,const g4b::HostReduction*red=nullptr,double*bcstats=nullptr,const double*pressure=nullptr,double*norms=nullptr,bool audit=false){
  auto t=smp::Clock::now();U.set(u);N.set(nut);K.set(k);F.set(nullptr);nb.set(nullptr);W.set(nullptr);err.set(nullptr);A.v.set(nullptr);B.v.set(nullptr);D.v.set(nullptr);G.v.set(nullptr);C.v.set(nullptr);sync();times[1]=smp::elapsed(t);t=smp::Clock::now();
  Request r{ne,n,cells.p,points.p,U.p,N.p,K.p,p,view(A),view(B),view(D),view(G),view(C),F.p,W.p,err.p,variant};r.cross_mode=compact;r.row_comp=rowcomp;r.fast_interior=fast;r.nodal=nb.p;r.wall_offsets=wo.p;
#ifdef __CUDACC__
  if(fast>=2&&variant==1){
   auto a=smp::Clock::now();::ck(assemble_cuda_moments(r,bulkids.p,bulkids.n,nullptr,0));sync();times[4]=smp::elapsed(a);
   a=smp::Clock::now();::ck(assemble_cuda_moments(r,nullptr,0,wallids.p,wallids.n));sync();times[5]=smp::elapsed(a);
#ifdef NODALS_WALL_SPLIT
   if(wallids.n&&wall_split_active(r)){
    times[8]=times[5];
    a=smp::Clock::now();wall_state_kernel<<<(wallids.n+127)/128,128>>>(r,wallids.p,wallids.n);::ck(cudaGetLastError());sync();times[9]=smp::elapsed(a);
    a=smp::Clock::now();wall_traction_kernel<<<(wallids.n+127)/128,128>>>(r,wallids.p,wallids.n);::ck(cudaGetLastError());sync();times[10]=smp::elapsed(a);
    times[5]=times[8]+times[9]+times[10];
   }
#endif

   times[6]=bulkids.n;times[7]=wallids.n;
  }else ::ck(assemble_cuda(r));
#else
  assemble_cpu(r);
#endif
  sync();times[2]=smp::elapsed(t);t=smp::Clock::now();int bad;err.get(&bad);if(bad)throw std::runtime_error("advanced flow assembly failed");if(fixed){g4b::static_add(A,D,G,nb,U,F,fixed,snb,gstats);if(pressure){if(audit){A.v.get(values[0]);D.v.get(values[2]);G.v.get(values[3]);C.v.get(values[4]);F.get(rhs);nb.get(nodal);}B.v.release();B.r.release();B.c.release();cells.release();points.release();N.release();K.release();bulkids.release();wallids.release();wo.release();err.release();handoff_flow(A,D,G,C,U,F,nb,nf,free,map,bc,red,pressure,norms,bcstats,audit);}else if(red)g4b::flow_reduce(A,D,G,nf,free,map,bc,red,bcstats);t=smp::Clock::now();}if(!pressure){A.v.get(values[0]);if(!fixed)B.v.get(values[1]);D.v.get(values[2]);G.v.get(values[3]);C.v.get(values[4]);F.get(rhs);if(compact==1)nb.get(nodal);}W.get(states);times[3]=smp::elapsed(t);
 }
};
static std::unique_ptr<FlowSpace> flow_session;
}
extern "C" int rans_flow_advanced(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*nut,const double*k,tet::Params p,const smp::Desc*m,double**v,double*rhs,tet::WallState*w,int variant,int persist,int compact,int rowcomp,int fast,double*nodal,double*times,char*msg,int cap){try{
 smp::reset_profile();auto t=smp::Clock::now();std::unique_ptr<rn::FlowSpace> local;rn::FlowSpace* f=nullptr;
 if(persist){if(variant==2||compact==2)throw std::runtime_error("static pass cannot use dynamic flow session");if(!rn::flow_session)rn::flow_session=std::make_unique<rn::FlowSpace>(n,ne,c,x,m,compact,variant,fast);f=rn::flow_session.get();if(f->n!=n||f->ne!=ne||f->compact!=compact||f->variant0!=variant||f->fast0!=fast)throw std::runtime_error("flow session shape/mode changed");}
 else{local=std::make_unique<rn::FlowSpace>(n,ne,c,x,m,compact,variant,fast);f=local.get();}sync();times[0]=smp::elapsed(t);f->run(u,nut,k,p,v,rhs,w,variant,rowcomp,fast,nodal,times);return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_flow_g4b(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*nut,const double*k,tet::Params p,const smp::Desc*m,double**v,double*rhs,tet::WallState*w,int variant,int persist,int compact,int rowcomp,int fast,double*nodal,double*times,const smp::Desc*fixed,const double*snb,double*gstats,int nf,const int*free,const int*map,const double*bc,const g4b::HostReduction*red,double*bcstats,char*msg,int cap){try{
 if(persist||compact!=1||variant==2||!fixed||!snb)throw std::runtime_error("G4B requires nonpersistent compact optimized flow");
 smp::reset_profile();auto t=smp::Clock::now();rn::FlowSpace f(n,ne,c,x,m,compact,variant,fast);sync();times[0]=smp::elapsed(t);f.run(u,nut,k,p,v,rhs,w,variant,rowcomp,fast,nodal,times,fixed,snb,gstats,nf,free,map,bc,red,bcstats);return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" void rans_flow_reset(){rn::pending.reset();rn::flow_session.reset();}
extern "C" double rans_live_bytes(){return double(smp::live_bytes);}

extern "C" int rans_scalar_packed(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*k,const double*tau,const double*dist,tet::Params p,smp::Desc m,int mode,double*v,double*rhs,double*num,double*den,int light,const int*offsets,int ndist,char*msg,int cap){try{if(!offsets||ndist<=0||offsets[ne]!=ndist)throw std::runtime_error("invalid packed wall distance");smp::reset_profile();rn::scalar(n,ne,c,x,u,k,tau,dist,p,m,mode,v,rhs,num,den,light,offsets,ndist);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

extern "C" int rans_flow_g4c2(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*nut,const double*k,tet::Params p,const smp::Desc*m,double**v,double*rhs,tet::WallState*w,int variant,int persist,int compact,int rowcomp,int fast,double*nodal,double*times,const smp::Desc*fixed,const double*snb,double*gstats,int nf,const int*free,const int*map,const double*bc,const g4b::HostReduction*red,double*bcstats,const double*pressure,double*norms,int audit,char*msg,int cap){try{if(persist||compact!=1||variant==2||!fixed||!pressure||rn::pending)throw std::runtime_error("G4C2 invalid handoff state");smp::reset_profile();auto t=smp::Clock::now();smp::Desc graph[5];std::copy_n(m,5,graph);for(auto&d:graph)d.v=nullptr;rn::FlowSpace f(n,ne,c,x,graph,compact,variant,fast);sync();times[0]=smp::elapsed(t);f.run(u,nut,k,p,v,rhs,w,variant,rowcomp,fast,nodal,times,fixed,snb,gstats,nf,free,map,bc,red,bcstats,pressure,norms,audit);return 0;}catch(const std::exception&e){rn::pending.reset();snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_g4c2_view(smp::DeviceFlow*out){if(!rn::pending)return 1;*out=rn::pending->view();return 0;}
extern "C" void rans_g4c2_release(){rn::pending.reset();}

// G4D1: one native call owns scalar assembly, restriction and BiCGStab.
// Geometry/fields and static diffusion are still host inputs. Only the free
// solution and scalar convergence metadata return in the non-audit path.
namespace rn {
RK void scalar_finish(int n,smp::View<double>A,const int*ids,const double*fullrhs,double*rhs,double*diag,int*bad){RLOOP(n){rhs[i]=fullrhs[ids[i]]-rhs[i];double v=0;for(int j=A.r[i];j<A.r[i+1];++j)if(A.c[j]==i)v=A.v[j];diag[i]=v;if(!(v>0&&std::isfinite(v)))tet::fail(bad);}}
void scalar_fused(int n,int ne,const Cell*c,const V*x,const double*u,const double*k,const double*tau,const double*dist,Params p,smp::Desc graph,int mode,int light,const int*offsets,int ndist,const double*fixed,smp::Desc reduced,const int*free,const int*map,const double*bc,double*y,double tol,int cap,int*it,double*rel,double*profile,double*auditH,double*auditF,double*auditM,double*auditR){
 if(mode<0||mode>1||graph.n!=n||graph.m!=n||reduced.n<=0||reduced.n>n||reduced.m!=reduced.n||reduced.nnz<0||reduced.nnz>graph.nnz||!free||!map||!bc||!y||!std::isfinite(tol)||tol<=0||cap<1|| (light&&!fixed))throw std::runtime_error("G4D1 invalid scalar input");
 if(offsets&&(ndist<=0||offsets[ne]!=ndist))throw std::runtime_error("G4D1 invalid packed wall distance");
 if(bool(auditH)!=bool(auditF)||bool(auditH)!=bool(auditM)||bool(auditH)!=bool(auditR))throw std::runtime_error("G4D1 incomplete audit buffers");
 std::fill_n(profile,10,0.);auto start=smp::Clock::now();graph.v=nullptr;reduced.v=nullptr;
 std::unique_ptr<smp::Mat<double>> H;Buf<double>F(0);
 scalar(n,ne,c,x,u,k,tau,dist,p,graph,mode,nullptr,nullptr,nullptr,nullptr,light,offsets,ndist,&H,&F);sync();profile[0]=smp::elapsed(start);
 if(fixed){const int chunk=262144;Buf<double>scratch(std::min(chunk,graph.nnz));for(int j=0;j<graph.nnz;j+=chunk){int z=std::min(chunk,graph.nnz-j);auto t=smp::Clock::now();g4b::upload(scratch.p,fixed+j,z);sync();profile[1]+=smp::elapsed(t);t=smp::Clock::now();g4b::launch_add(z,H->v.p+j,scratch.p);sync();profile[2]+=smp::elapsed(t);}}
 if(auditH){H->v.get(auditH);F.get(auditF);}
 auto t=smp::Clock::now();int nr=reduced.n;smp::Mat<double>M(reduced);Buf<double>R(nr),D(nr),X(nr,y);
 {Buf<int>ids(nr,free),fm(n,map),bad(1);Buf<double>bv(n,bc);sync();profile[3]=smp::elapsed(t);t=smp::Clock::now();g4b::launch_reduce(nr,H->view(),ids.p,fm.p,M.r.p,M.v.p,bv.p,R.p,bad.p);RR(scalar_finish,nr,M.view(),ids.p,F.p,R.p,D.p,bad.p);int fail;bad.get(&fail);if(fail)throw std::runtime_error("G4D1 invalid reduced graph or scalar diagonal");sync();profile[4]=smp::elapsed(t);}
 if(auditH){M.v.get(auditM);R.get(auditR);}
 H.reset();F.release(); // Release the full operator before allocating Krylov vectors.
 t=smp::Clock::now();bic_device(M.view(),D.p,R.p,X.p,tol,cap,it,rel);sync();profile[5]=smp::elapsed(t);t=smp::Clock::now();X.get(y);profile[6]=smp::elapsed(t);
#ifdef __CUDACC__
 // Explicit payloads only: excludes Krylov dot/norm scalar reductions, CUDA zeroing and static setup.
 profile[7]=sizeof(Cell)*double(ne)+sizeof(V)*double(n)+8.*(5.*n+(offsets?ndist:27.*ne)) +4.*(offsets?ne+1.:0.)+4.*(n+1.+graph.nnz)+ (fixed?8.*graph.nnz:0.)+4.*(nr+1.+reduced.nnz+nr+n)+8.*(nr+n);
 profile[8]=8.*nr+8.; // assembly and BC error flags, plus candidate solution
 if(auditH)profile[8]+=8.*(graph.nnz+double(n)+reduced.nnz+nr);
#endif
 profile[9]=double(smp::peak_bytes);
}
}
extern "C" int rans_scalar_g4d1(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*k,const double*tau,const double*dist,tet::Params p,smp::Desc graph,int mode,int light,const int*offsets,int ndist,const double*fixed,smp::Desc reduced,const int*free,const int*map,const double*bc,double*y,double tol,int maxit,int*it,double*rel,double*profile,double*auditH,double*auditF,double*auditM,double*auditR,char*msg,int cap){try{smp::reset_profile();rn::scalar_fused(n,ne,c,x,u,k,tau,dist,p,graph,mode,light,offsets,ndist,fixed,reduced,free,map,bc,y,tol,maxit,it,rel,profile,auditH,auditF,auditM,auditR);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

extern "C" void rans_scalar_profile(double* p){for(int i=0;i<3;i++)p[i]=rn::scalar_profile[i];}

extern "C" int rans_nut_project(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*k,const double*tau,const double*dist,tet::Params p,int light,const int*offsets,int ndist,double*num,double*den,char*msg,int cap){try{smp::reset_profile();rn::nut_project(n,ne,c,x,u,k,tau,dist,p,light,offsets,ndist,num,den);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

extern "C" int rans_scalar_split(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*k,const double*tau,const double*dist,tet::Params p,smp::Desc m,int mode,double*v,double*rhs,double*num,double*den,int light,const int*offsets,int ndist,const int*groups,int nbulk,char*msg,int cap){try{
#ifdef NODALS_SCALAR_DIRECT
if(!groups||nbulk<0||nbulk>ne||(offsets&&(ndist<=0||offsets[ne]!=ndist)))throw std::runtime_error("invalid scalar group or distance array");
smp::reset_profile();rn::scalar(n,ne,c,x,u,k,tau,dist,p,m,mode,v,rhs,num,den,light,offsets,ndist,nullptr,nullptr,groups,nbulk);return 0;
#else
throw std::runtime_error("scalar split requires direct reconstruction");
#endif
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" void rans_scalar_split_profile(double*p){p[0]=rn::scalar_split_profile[0];p[1]=rn::scalar_split_profile[1];}

extern "C" int rans_formulation_abi(){return 1;}
