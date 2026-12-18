#include <cstdlib>
#include <cstring>
#include <climits>
#include "simple_native.hpp"
#include "g4b_ops.hpp"
namespace rn {
inline bool p10(int bit){const char*s=std::getenv("NODALS_P10");return s&&(std::atoi(s)&bit);}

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
#define RLOOP(n) for(int i=0;i<(n);i++)
#define RR(k,n,...) k(n,__VA_ARGS__)
#endif
#include "perf3_cache.hpp"
// Same nodal graph as flow C. Use cached row-relative offsets only when enabled.
RD void perf3_scalar_scatter(Request r,const Work&w,CSR m,int i,int j,double v){
 int row=w.pn[i],col=w.pn[j];
 if(!r.slot_cache){scatter(m,row,col,v,r.err);return;}
 int off=r.slot_cache[16*w.element+4*i+j],p=m.row[row]+off;
 if(off<0||p>=m.row[row+1]||m.col[p]!=col||!std::isfinite(v)){fail(r.err);return;}add(m.val+p,v);
}
struct ScalarRequest {Request r; const double* tau,*dist; CSR M; double* rhs,*num,*den; int mode,light; const int* dist_offsets;double* strain9=nullptr;int verify9=0;};
RD void element(ScalarRequest s,int e){auto r=s.r;Work w;if(!load(r,e,w)){fail(r.err);return;}double a[16]={},b[4]={},num[4]={},den[4]={};if(s.mode==3){for(int j=0;j<4;j++)for(int l=0;l<4;l++)perf3_scalar_scatter(r,w,s.M,j,l,w.g.vol*r.p.nu*dot(w.g.g[j],w.g.g[l]));return;}bool light=(s.light==1||s.light==3)&&!(r.p.bf&&w.nf);for(int q=0;q<(light?4:27);q++){double N[4],wt;if(light)rule_light(q,N,wt);else rule(q,N,wt);wt*=w.g.vol;Basis B[12];basis(w.g,w.f,r.p.bf?w.nf:0,N,B);V u{},gk{},gt{},gw{},pos{};double gu[3][3]={},k=0,tau=0;for(int j=0;j<4;j++){int node=w.pn[j];k+=N[j]*w.k[j];tau+=N[j]*s.tau[node];for(int d=0;d<3;d++){gk[d]+=w.k[j]*w.g.g[j][d];gt[d]+=s.tau[node]*w.g.g[j][d];pos[d]+=N[j]*r.points[node][d];}}for(int j=0;j<12;j++)for(int d=0;d<3;d++){u[d]+=B[j].v[d]*w.u[j];for(int l=0;l<3;l++)gu[d][l]+=B[j].g[d][l]*w.u[j];}k=fmax(k,1e-12);tau=fmax(tau,1e-8);double om=1/tau,nu=r.p.nu,S2=0,div=0;for(int d=0;d<3;d++){gw[d]=-om*om*gt[d];div+=gu[d][d];for(int l=0;l<3;l++){double v=gu[d][l]+gu[l][d];S2+=.5*v*v;}}double dist=fmax(s.dist[(s.dist_offsets?s.dist_offsets[e]:27*e)+q],1e-8),d2=dist*dist,dk=dot(gk,gw),CD=fmax(2*.856*dk/om,1e-10),a11=sqrt(k)/(.09*om*dist),a12=500*nu/(d2*om),a13=4*.856*k/(CD*d2),a1=fmin(fmin(fmax(a11,a12),a13),10.),a2=fmin(fmax(2*a11,a12),10.),F1=tanh(a1*a1*a1*a1),F2=tanh(a2*a2),sk=.85*F1+1-F1,sw=.5*F1+.856*(1-F1),beta=.075*F1+.0828*(1-F1),gamma=5./9*F1+.44*(1-F1),nt=.31*k/fmax(.31*om,sqrt(S2)*F2),pm=fmax(0.,S2-2./3*div*div),pk=fmin(nt*pm,.9*k*om),op=gamma*(nt>1e-12*nu?pk/fmax(nt,1e-20):pm),cross=2*.856*(1-F1)*dk/om,D=nu+sw*nt,react=2*D*dot(gw,gw)*tau*tau+(op+fmax(cross,0.))*tau,src=beta+fmax(-cross,0.)*tau*tau;if(s.mode==0){D=nu+sk*nt;react=.09*om;src=pk;}if(!std::isfinite(nt+react+src)||!(D>0)){fail(r.err);return;}if(s.mode==2){for(int j=0;j<4;j++){num[j]+=wt*N[j]*nt;den[j]+=wt*N[j];}continue;}double metric=0;for(int j=0;j<3;j++)for(int l=0;l<3;l++)metric+=u[j]*w.g.metric[j][l]*u[l];double tm=1/sqrt(36*D*D*w.g.m2+metric+react*react),adv[4];for(int j=0;j<4;j++)adv[j]=dot(u,w.g.g[j]);for(int j=0;j<4;j++){double test=N[j]+tm*adv[j];b[j]+=wt*test*src;for(int l=0;l<4;l++)a[4*j+l]+=wt*((D-(s.light?nu:0.))*dot(w.g.g[j],w.g.g[l])+test*(adv[l]+react*N[l]));}}
for(int j=0;j<4;j++){int row=w.pn[j];if(s.mode==2){add(s.num+row,num[j]);add(s.den+row,den[j]);}else{add(s.rhs+row,b[j]);for(int l=0;l<4;l++)perf3_scalar_scatter(r,w,s.M,j,l,a[4*j+l]);}}}
#ifdef NODALS_SCALAR_DIRECT
template<int Group=-1,int Pass=-1> RD void element_direct(ScalarRequest s,int e){auto r=s.r;Work w;if(!load(r,e,w)){fail(r.err);return;}double a[16]={},b[4]={};
if constexpr(Pass>=0)s.mode=Pass;
const bool reuse9=(Pass==1&&s.strain9!=nullptr);
const bool calc9=!reuse9||s.verify9;
const int nf=Group==0?0:(r.p.bf?w.nf:0);
const bool light=Group==0?true:(Group==1?false:((s.light==1||s.light==3)&&!nf));
const bool bubble=Group==0?false:(Group==1?true:nf!=0);
// All dynamic quantities below are recomputed from the current fields on EACH scalar pass.
V gk{},gt{};double gu0[3][3]={},gg[4][4],amp[4]={};
for(int j=0;j<4;j++){
 const double tj=s.tau[w.pn[j]];
 for(int d=0;d<3;d++){
  gk[d]+=w.k[j]*w.g.g[j][d];gt[d]+=tj*w.g.g[j][d];
  if(calc9)for(int l=0;l<3;l++)gu0[d][l]+=w.u[4*d+j]*w.g.g[j][l];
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
double S0=sqrt(S20),pm0=fmax(0.,S20-2./3*div0*div0);
if(Pass==0&&s.strain9){s.strain9[2*e]=S0;s.strain9[2*e+1]=pm0;}
if(reuse9){
 double a9=s.strain9[2*e],b9=s.strain9[2*e+1];
 if(s.verify9&&(!(fabs(S0-a9)<=1.e-12*(1.+fabs(S0)))||!(fabs(pm0-b9)<=1.e-12*(1.+fabs(pm0))))){fail(r.err);return;}
 S0=a9;pm0=b9;
}
for(int q=0;q<(light?4:27);q++){
 double N[4],wt;if(light)rule_light(q,N,wt);else rule(q,N,wt);wt*=w.g.vol;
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
 if(bubble){S2=0;div=0;for(int d=0;d<3;d++){div+=gu[d][d];for(int l=0;l<3;l++){double v=gu[d][l]+gu[l][d];S2+=.5*v*v;}}}double dist=fmax(s.dist[(s.dist_offsets?s.dist_offsets[e]:27*e)+q],1e-8),d2=dist*dist,dk=dot(gk,gw),CD=fmax(2*.856*dk/om,1e-10),a11=sqrt(k)/(.09*om*dist),a12=500*nu/(d2*om),a13=4*.856*k/(CD*d2),a1=fmin(fmin(fmax(a11,a12),a13),10.),a2=fmin(fmax(2*a11,a12),10.),F1=tanh(a1*a1*a1*a1),F2=tanh(a2*a2),sk=.85*F1+1-F1,sw=.5*F1+.856*(1-F1),beta=.075*F1+.0828*(1-F1),gamma=5./9*F1+.44*(1-F1),nt=.31*k/fmax(.31*om,(bubble?sqrt(S2):S0)*F2),pm=bubble?fmax(0.,S2-2./3*div*div):pm0,pk=fmin(nt*pm,.9*k*om),op=gamma*(nt>1e-12*nu?pk/fmax(nt,1e-20):pm),cross=2*.856*(1-F1)*dk/om,D=nu+sw*nt,react=2*D*dot(gw,gw)*tau*tau+(op+fmax(cross,0.))*tau,src=beta+fmax(-cross,0.)*tau*tau;if(s.mode==0){D=nu+sk*nt;react=.09*om;src=pk;}if(!std::isfinite(nt+react+src)||!(D>0)){fail(r.err);return;}double metric=0;for(int j=0;j<3;j++)for(int l=0;l<3;l++)metric+=u[j]*w.g.metric[j][l]*u[l];double tm=1/sqrt(36*D*D*w.g.m2+metric+react*react),adv[4];for(int j=0;j<4;j++)adv[j]=dot(u,w.g.g[j]);for(int j=0;j<4;j++){double test=N[j]+tm*adv[j];b[j]+=wt*test*src;for(int l=0;l<4;l++)a[4*j+l]+=wt*((D-(s.light?nu:0.))*gg[j][l]+test*(adv[l]+react*N[l]));}}
for(int j=0;j<4;j++){int row=w.pn[j];add(s.rhs+row,b[j]);for(int l=0;l<4;l++)perf3_scalar_scatter(r,w,s.M,j,l,a[4*j+l]);}}
template<int Pass> RD void scalar10(ScalarRequest s,int e){auto r=s.r;Work v10;if(!load(r,e,v10)){fail(r.err);return;}
 Work10 w;convert10(v10,w);s.mode=Pass;constexpr bool light=true,bubble=false,calc9=true;float a[16]={},b[4]={};
V10 gk{},gt{};float gu0[3][3]={},gg[4][4],amp[4]={};
for(int j=0;j<4;j++){
 const float tj=float(s.tau[w.pn[j]]);
 for(int d=0;d<3;d++){
  gk[d]+=w.k[j]*w.g.g[j][d];gt[d]+=tj*w.g.g[j][d];
  if(calc9)for(int l=0;l<3;l++)gu0[d][l]+=w.u[4*d+j]*w.g.g[j][l];
 }
 for(int l=0;l<4;l++)gg[j][l]=dot(w.g.g[j],w.g.g[l]);
}
float S20=0,div0=0;
for(int d=0;d<3;d++){div0+=gu0[d][d];for(int l=0;l<3;l++){float v=gu0[d][l]+gu0[l][d];S20+=.5f*v*v;}}
float S0=sqrtf(S20),pm0=fmaxf(0.f,S20-2.f/3*div0*div0);
for(int q=0;q<(light?4:27);q++){
 float N[4],wt;rule_light10(q,N,wt);wt*=w.g.vol;
 V10 u{},gw{};float gu[3][3],k=0,tau=0;
 for(int j=0;j<4;j++){
  k+=N[j]*w.k[j];tau+=N[j]*float(s.tau[w.pn[j]]);
  for(int d=0;d<3;d++)u[d]+=N[j]*w.u[4*d+j];
 }
 k=fmaxf(k,1e-12f);tau=fmaxf(tau,1e-8f);float om=1/tau,nu=float(r.p.nu),S2=S20,div=div0;
 for(int d=0;d<3;d++)gw[d]=-om*om*gt[d];
float dist=fmaxf(float(s.dist[(s.dist_offsets?s.dist_offsets[e]:27*e)+q]),1e-8f),d2=dist*dist,dk=dot(gk,gw),CD=fmaxf(2*.856f*dk/om,1e-10f),a11=sqrtf(k)/(.09f*om*dist),a12=500*nu/(d2*om),a13=4*.856f*k/(CD*d2),a1=fminf(fminf(fmaxf(a11,a12),a13),10.f),a2=fminf(fmaxf(2*a11,a12),10.f),F1=tanhf(a1*a1*a1*a1),F2=tanhf(a2*a2),sk=.85f*F1+1-F1,sw=.5f*F1+.856f*(1-F1),beta=.075f*F1+.0828f*(1-F1),gamma=5.f/9*F1+.44f*(1-F1),nt=.31f*k/fmaxf(.31f*om,(bubble?sqrtf(S2):S0)*F2),pm=bubble?fmaxf(0.f,S2-2.f/3*div*div):pm0,pk=fminf(nt*pm,.9f*k*om),op=gamma*(nt>1e-12f*nu?pk/fmaxf(nt,1e-20f):pm),cross=2*.856f*(1-F1)*dk/om,D=nu+sw*nt,react=2*D*dot(gw,gw)*tau*tau+(op+fmaxf(cross,0.f))*tau,src=beta+fmaxf(-cross,0.f)*tau*tau;if(s.mode==0){D=nu+sk*nt;react=.09f*om;src=pk;}if(!std::isfinite(nt+react+src)||!(D>0)){fail(r.err);return;}float metric=0;for(int j=0;j<3;j++)for(int l=0;l<3;l++)metric+=u[j]*w.g.metric[j][l]*u[l];float tm=1/sqrtf(36*D*D*w.g.m2+metric+react*react),adv[4];for(int j=0;j<4;j++)adv[j]=dot(u,w.g.g[j]);for(int j=0;j<4;j++){float test=N[j]+tm*adv[j];b[j]+=wt*test*src;for(int l=0;l<4;l++)a[4*j+l]+=wt*((D-(s.light?nu:0.f))*gg[j][l]+test*(adv[l]+react*N[l]));}}
for(int j=0;j<4;j++){int row=w.pn[j];add(s.rhs+row,b[j]);for(int l=0;l<4;l++)perf3_scalar_scatter(r,v10,s.M,j,l,a[4*j+l]);}}

RK void k10_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)scalar10<0>(s,ids[i]);}
RK void tau10_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)scalar10<1>(s,ids[i]);}
RK void scalar_direct_kernel(int n,ScalarRequest s){RLOOP(n)element_direct(s,i);}
RK void k9_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)element_direct<0,0>(s,ids[i]);}
RK void tau9_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)element_direct<0,1>(s,ids[i]);}
RK void scalar_interior_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)element_direct<0>(s,ids[i]);}
RK void scalar_wall_kernel(int n,ScalarRequest s,const int*ids){RLOOP(n)element_direct<1>(s,ids[i]);}
#endif
RK void scalar_kernel(int n,ScalarRequest s){RLOOP(n)element(s,i);}
CSR view(smp::Mat<double>&a){return{a.n,a.m,a.r.p,a.c.p,a.v.p};}
// Host/device bridge: no external executable or repeated CUDA context startup.
void flow(int n,int ne,const Cell* c,const V*x,const double*u,const double*nut,const double*k,Params p,const smp::Desc* m,double** values,double*rhs,WallState*states,int variant=0){if(perf3_active)throw std::runtime_error("PERF3 requires advanced flow path");Buf<Cell> cells(ne,c);Buf<V> points(n,x);Buf<double> U(3*n,u),N(n,nut),K(n,k),F(3*n);Buf<WallState> W(4*ne);Buf<int> err(1);smp::Mat<double>A(m[0]),B(m[1]),D(m[2]),G(m[3]),C(m[4]);Request r{ne,n,cells.p,points.p,U.p,N.p,K.p,p,view(A),view(B),view(D),view(G),view(C),F.p,W.p,err.p,variant};
#ifdef __CUDACC__
::ck(assemble_cuda(r));
#else
assemble_cpu(r);
#endif
int bad;err.get(&bad);if(bad)throw std::runtime_error("flow assembly failed");A.v.get(values[0]);B.v.get(values[1]);D.v.get(values[2]);G.v.get(values[3]);C.v.get(values[4]);F.get(rhs);W.get(states);}
static double scalar_profile[3]={};
static double scalar_split_profile[2]={};
#include "nut_projection.hpp"
void scalar(int n,int ne,const Cell*c,const V*x,const double*u,const double*k,const double*tau,const double*dist,Params p,smp::Desc m,int mode,double* val,double* rhs,double*num,double*den,int light=0,const int* offsets=nullptr,int ndist=0,std::unique_ptr<smp::Mat<double>>* retained=nullptr,Buf<double>* retained_rhs=nullptr,const int* groups=nullptr,int nbulk=0){perf3_check_mesh(n,ne,c,x);scalar_split_profile[0]=scalar_split_profile[1]=0;auto begin=smp::Clock::now();Buf<Cell> cells(ne,c);Buf<V> points(n,x);Buf<double> U(3*n,u),K(n,k),T(n,tau),Dist(offsets?ndist:27*ne,dist),N(n),F(n),Num(n),Den(n);Buf<int> err(1),Off(offsets?ne+1:0,offsets);Buf<int> ids(groups?ne:0,groups);smp::Mat<double>M(m);Request r{};r.ne=ne;r.np=n;r.cells=cells.p;r.points=points.p;r.u=U.p;r.nut=N.p;r.k=K.p;r.p=p;r.err=err.p;perf3_attach(r);ScalarRequest s{r,T.p,Dist.p,view(M),F.p,Num.p,Den.p,mode,light,Off.p};sync();scalar_profile[0]=smp::elapsed(begin);begin=smp::Clock::now();
#ifdef NODALS_SCALAR_DIRECT
if(groups){
 if((mode!=0&&mode!=1)||!p.bf||(light!=1&&light!=3)||nbulk<0||nbulk>ne)throw std::runtime_error("invalid scalar split configuration");
 auto t=smp::Clock::now();if(nbulk){if(p10(2)&&s.r.geo_cache){if(s.mode==0){RR(k10_kernel,nbulk,s,ids.p);}else{RR(tau10_kernel,nbulk,s,ids.p);}}else{RR(scalar_interior_kernel,nbulk,s,ids.p);}sync();}scalar_split_profile[0]=nbulk?smp::elapsed(t):0.;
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
inline void product(int n,tet::CSR a,tet::CSR b,tet::CSR c,int*err){for(int i=0;i<n;i++){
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

struct Perf4FlowStatic {
 Buf<double> a,b,bt;
 Perf4FlowStatic(int na,const double*A,int nb,const double*B,int ng,const double*G):a(na,A),b(nb,B),bt(ng,G){}
};
static std::unique_ptr<Perf4FlowStatic> perf4_flow_static;


RK void p8copy(int n,const double*src,double*dst){RLOOP(n)dst[i]=src[i];}
struct Packed8 {
 Buf<int> dest{0};Buf<double> fixed{0};
 void build(smp::Mat<double>&mat,Buf<double>&stat,smp::Desc red,const int*rows,const int*fm,const double*bc){
  std::vector<int> r(mat.r.n),c(mat.c.n),pos(mat.c.n,-1);
  std::vector<double> full(stat.n),packed(red.nnz);
  mat.r.get(r.data());mat.c.get(c.data());stat.get(full.data());
  if(stat.n!=mat.c.n)throw std::runtime_error("P8E static shape");
  int at=0;
  for(int i=0;i<red.n;i++){
   int row=rows?rows[i]:i;
   for(int j=r[row];j<r[row+1];j++){
    int col=c[j],k=fm?fm[col]:col;
    if(k>=0){
     if(at>=red.nnz||red.c[at]!=k)throw std::runtime_error("P8E column mismatch");
     pos[j]=at;packed[at++]=full[j];
    }else if(bc&&bc[col]!=0){pos[j]=int(packed.size());packed.push_back(full[j]);}
   }
   if(at!=red.r[i+1])throw std::runtime_error("P8E row mismatch");
  }
  if(packed.size()>full.size())throw std::runtime_error("P8E size");
  dest=Buf<int>(pos.size(),pos.data());fixed=Buf<double>(packed.size(),packed.data());
 }
 void init(double*out){RR(p8copy,fixed.n,fixed.p,out);}
};
struct Direct8 {Packed8 a,d,g;};
inline int mode9(){const char*s=std::getenv("NODALS_P9");return s?std::atoi(s):0;}
struct Plan9 {
 int kind=0;Buf<int> sorted{0};std::vector<int> off;
 void init(int n,const Cell*c,const smp::Desc*m,const std::vector<int>&ids){
  kind=mode9();if(!kind)return;
  if(kind<1||kind>5||ids.empty())throw std::runtime_error("P9 invalid bulk mode");
  auto start=smp::Clock::now();
  auto C=m[4];if(C.n!=n||C.m!=n||C.nnz>INT_MAX/9)throw std::runtime_error("P9 graph size");
  // Verify once before using unchecked striped addresses in the hot kernel.
  for(int op:{0,2,3}){
   auto M=m[op];int nr=op==2?1:3,nc=op==3?1:3;
   if(M.n!=nr*n||M.m!=nc*n||M.nnz!=nr*nc*C.nnz)throw std::runtime_error("P9 graph shape");
   for(int a=0;a<nr;a++)for(int i=0;i<n;i++){
    int w=C.r[i+1]-C.r[i],base=nc*(a*C.nnz+C.r[i]);
    if(M.r[a*n+i]!=base||M.r[a*n+i+1]!=base+nc*w)throw std::runtime_error("P9 CSR row layout");
    for(int b=0;b<nc;b++)for(int j=0;j<w;j++)
     if(M.c[base+b*w+j]!=b*n+C.c[C.r[i]+j])throw std::runtime_error("P9 CSR column layout");
   }
  }
  if(kind==3||kind==5){
   std::vector<std::vector<int>> groups;
   std::vector<std::vector<int>> used(n);std::vector<int> mark;
   for(int e:ids){
    for(int node:c[e].node){
     if(node<0||node>=n)throw std::runtime_error("P9 node range");
     for(int k:used[node])mark[k]=e;
    }
    int g=0;while(g<int(mark.size())&&mark[g]==e)g++;
    if(g==int(mark.size())){mark.push_back(-1);groups.emplace_back();}
    groups[g].push_back(e);for(int node:c[e].node)used[node].push_back(g);
   }
   std::vector<int> flat,owner(n,-1);off.push_back(0);
   for(int g=0;g<int(groups.size());g++){
    for(int e:groups[g]){
     for(int node:c[e].node){if(owner[node]==g)throw std::runtime_error("P9 colour conflict");owner[node]=g;}
     flat.push_back(e);
    }
    off.push_back(int(flat.size()));
   }
   if(flat.size()!=ids.size())throw std::runtime_error("P9 incomplete colours");
   sorted=Buf<int>(flat.size(),flat.data());
  }
  printf("PERF9_PLAN kind=%d bulk=%d colours=%d extra_bytes=%d setup_s=%.6f\n",kind,int(ids.size()),off.empty()?0:int(off.size()-1),sorted.n*4,smp::elapsed(start));fflush(stdout);
 }
};

struct FlowSpace {
 Plan9 opt9;
 std::unique_ptr<Direct8> direct;
 int n,ne,compact,variant0,fast0;std::vector<int> off;CellGroups groups;Buf<int> bulkids,wallids;
 Buf<Cell> cells;Buf<V> points;Buf<double> U,N,K,F,nb;Buf<WallState> W;Buf<int> err,wo;
 smp::Mat<double> A,B,D,G,C;
 FlowSpace(int n_,int ne_,const Cell*c,const V*x,const smp::Desc*m,int mode,int variant,int fast):n(n_),ne(ne_),compact(mode),variant0(variant),fast0(fast),off(offsets(c,ne_)),groups(c,ne_,fast>=2&&variant==1),bulkids(groups.bulk.size(),groups.bulk.data()),wallids(groups.wall.size(),groups.wall.data()),cells(ne,c),points(n,x),U(3*n),N(n),K(n),F(3*n),nb(mode==1?9*n:0),W(variant==2?0:off.back()),err(1),wo(ne+1,off.data()),A(m[0]),B(m[1]),D(m[2]),G(m[3]),C(m[4]){perf3_check_mesh(n,ne,c,x);if(variant==1&&fast>=2&&!mode)opt9.init(n,c,m,groups.bulk);}
 void run(const double*u,const double*nut,const double*k,Params p,double** values,double*rhs,WallState*states,int variant,int rowcomp,int fast,double*nodal,double*times,const smp::Desc*fixed=nullptr,const double*snb=nullptr,double*gstats=nullptr,int nf=0,const int*free=nullptr,const int*map=nullptr,const double*bc=nullptr,const g4b::HostReduction*red=nullptr,double*bcstats=nullptr,const double*pressure=nullptr,double*norms=nullptr,bool audit=false,bool p5_device=false){
  auto t=smp::Clock::now();if(!p5_device||u){U.set(u);N.set(nut);K.set(k);}F.set(nullptr);nb.set(nullptr);W.set(nullptr);err.set(nullptr);bool p8e=p5_device&&bool(direct);
  if(p8e){direct->a.init(A.v.p);direct->d.init(D.v.p);direct->g.init(G.v.p);}
  else{A.v.set(nullptr);B.v.set(nullptr);D.v.set(nullptr);G.v.set(nullptr);}
  C.v.set(nullptr);sync();times[1]=smp::elapsed(t);t=smp::Clock::now();
  Request r{ne,n,cells.p,points.p,U.p,N.p,K.p,p,view(A),view(B),view(D),view(G),view(C),F.p,W.p,err.p,variant};r.cross_mode=compact;r.row_comp=rowcomp;r.fast_interior=fast;r.nodal=nb.p;r.wall_offsets=wo.p;perf3_attach(r);
  if(p8e){r.ma8=direct->a.dest.p;r.md8=direct->d.dest.p;r.mg8=direct->g.dest.p;}
  if(variant==1 && r.slot_cache && r.geo_cache && !compact && fast>=2){
   const char* flags=std::getenv("NODALS_P8");
   r.bulk8_enabled=flags&&std::strchr(flags,'D');
   r.kind9=opt9.kind;if(p10(1)&&r.kind9==4)r.kind9=6;
   if(r.kind9&&(!r.bulk8_enabled||p8e))throw std::runtime_error("P9 needs ABCD");
   static bool printed=false;
   if(r.bulk8_enabled&&!printed){printf("PERF8_BULK active\n");fflush(stdout);printed=true;}
  }
#ifdef __CUDACC__
  if(fast>=2&&variant==1){
   auto a=smp::Clock::now();if(r.kind9){
    if(r.kind9==6){if(bulkids.n){bulk10<<<(bulkids.n+7)/8,128>>>(r,bulkids.p,bulkids.n);::ck(cudaGetLastError());}}else if(opt9.off.empty())::ck(launch9(r.kind9,r,bulkids.p,bulkids.n));
    else for(int j=1;j<int(opt9.off.size());j++){
      int start=opt9.off[j-1];::ck(launch9(r.kind9,r,opt9.sorted.p+start,opt9.off[j]-start));
    }
   }else ::ck(assemble_cuda_moments(r,bulkids.p,bulkids.n,nullptr,0));sync();times[4]=smp::elapsed(a);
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
  std::vector<int> host9;
  if(r.kind9&&opt9.sorted.n){host9.assign(opt9.sorted.p,opt9.sorted.p+opt9.sorted.n);host9.insert(host9.end(),groups.wall.begin(),groups.wall.end());r.order9=host9.data();}
  assemble_cpu(r);
#endif
  sync();times[2]=smp::elapsed(t);t=smp::Clock::now();int bad;err.get(&bad);if(bad)throw std::runtime_error("advanced flow assembly failed");
  bool p4add=bool(perf4_flow_static)&&variant==1&&!p8e;
  if(p4add){if(compact||fixed||A.v.n!=perf4_flow_static->a.n||D.v.n!=perf4_flow_static->b.n||G.v.n!=perf4_flow_static->bt.n)throw std::runtime_error("PERF4 static graph mismatch");auto ts=smp::Clock::now();g4b::launch_add(A.v.n,A.v.p,perf4_flow_static->a.p);g4b::launch_add(D.v.n,D.v.p,perf4_flow_static->b.p);g4b::launch_add(G.v.n,G.v.p,perf4_flow_static->bt.p);sync();times[11]=smp::elapsed(ts);t=smp::Clock::now();}
  if(fixed){g4b::static_add(A,D,G,nb,U,F,fixed,snb,gstats);if(pressure){if(audit){A.v.get(values[0]);D.v.get(values[2]);G.v.get(values[3]);C.v.get(values[4]);F.get(rhs);nb.get(nodal);}B.v.release();B.r.release();B.c.release();cells.release();points.release();N.release();K.release();bulkids.release();wallids.release();wo.release();err.release();handoff_flow(A,D,G,C,U,F,nb,nf,free,map,bc,red,pressure,norms,bcstats,audit);}else if(red)g4b::flow_reduce(A,D,G,nf,free,map,bc,red,bcstats);t=smp::Clock::now();}if(!pressure&&!p5_device){A.v.get(values[0]);if(!fixed&&!p4add)B.v.get(values[1]);D.v.get(values[2]);G.v.get(values[3]);C.v.get(values[4]);F.get(rhs);if(compact==1)nb.get(nodal);}if(states)W.get(states);times[3]=smp::elapsed(t);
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
namespace rn {void perf4_reset_scalar();void perf5_reset_fields();}
extern "C" void rans_flow_reset(){rn::perf5_reset_fields();rn::pending.reset();rn::flow_session.reset();rn::perf4_reset_scalar();rn::perf4_flow_static.reset();rn::perf3_active=false;rn::perf3_cache.reset();}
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


// Each scalar has a different reduced graph. Build its ordering exactly once
// from the existing host graph at bootstrap. Cache the permutation in VRAM.
static bool p7fixed=false;
struct P7Ordering {
 std::vector<int> off;
 Buf<int> rows;
 Buf<double> residual,sum;
 explicit P7Ordering(smp::Desc d):rows(d.n),residual(d.n),sum(1){
   int n=d.n;
   if(n<=0 || d.m!=n || !d.r || !d.c || d.r[0]!=0 || d.r[n]!=d.nnz)
     throw std::runtime_error("PERF7 invalid scalar graph");
   std::vector<int> col(n,-1),seen(n,-1),perm(n);
   int nc=0;
   for(int i=0;i<n;i++){
     if(d.r[i]>=d.r[i+1] || d.r[i+1]>d.nnz)throw std::runtime_error("PERF7 invalid scalar row");
     for(int j=d.r[i];j<d.r[i+1];j++){
       int a=d.c[j];
       if(a<0 || a>=n)throw std::runtime_error("PERF7 bad column");
       if(col[a]>=0)seen[col[a]]=i;
     }
     int c=0;
     while(c<nc && seen[c]==i)++c;
     col[i]=c;
     if(c==nc)++nc;
   }
   off.assign(nc+1,0);
   for(int i=0;i<n;i++){
     ++off[col[i]+1];
     for(int j=d.r[i];j<d.r[i+1];j++)
       if(d.c[j]!=i && col[d.c[j]]==col[i])
         throw std::runtime_error("PERF7 scalar color conflict");
   }
   for(int c=0;c<nc;c++)off[c+1]+=off[c];
   auto pos=off;
   for(int i=0;i<n;i++)perm[pos[col[i]]++]=i;
   rows.set(perm.data());
   printf("PERF7_FGS rows=%d colors=%d sweeps=2\n",n,nc);
 }
};
RK void p7_color_step(int n,const int*ids,smp::View<double> a,const double*diag,
                       const double*b,double*x){
 RLOOP(n){
   const int row=ids[i];
   double res=b[row];
   for(int j=a.r[row];j<a.r[row+1];++j)res-=a.v[j]*x[a.c[j]];
   x[row]+=res/diag[row];
 }
}

struct Perf4ScalarReduced {
 std::unique_ptr<P7Ordering> order7;
 smp::Mat<double> M;Buf<double> R,D,X,bc;Buf<int> ids,map,bad;
 Perf4ScalarReduced(smp::Desc d,int n,const int*free,const int*fm):M(d),R(d.n),D(d.n),X(d.n),bc(n),ids(d.n,free),map(n,fm),bad(1){if(p7fixed)order7=std::make_unique<P7Ordering>(d);}
};

inline void p7_solve(Perf4ScalarReduced&q,double tol,int cap,int*it,double*rel){
 if(!p7fixed){
   bic_device(q.M.view(),q.D.p,q.R.p,q.X.p,tol,cap,it,rel);return;
 }
 if(!q.order7)throw std::runtime_error("PERF7 missing color plan");
 auto &p=*q.order7;
 int n=q.M.n;
 auto residual_norm=[&](){
   RR(smp::assign<double>,n,p.residual.p,q.R.p);
   RR(smp::mv<double>,n,q.M.view(),q.X.p,p.residual.p,-1.,1.);
   return smp::norm(n,p.residual.p,p.sum);
 };
 // q.X contains the previous nonlinear field, restricted to free DOFs.
 // D holds the diagonal, not its reciprocal. No early exit or Krylov solve.
 double initial=residual_norm();
 *it=0;
 for(int pass=0;pass<2;++pass){
   for(int c=0;c+1<int(p.off.size());++c){
     int start=p.off[c],count=p.off[c+1]-start;
     RR(p7_color_step,count,p.rows.p+start,q.M.view(),q.D.p,q.R.p,q.X.p);
   }
   ++*it;
 }
 double final_norm=residual_norm();
 *rel=final_norm/std::max(initial,1.e-300);
 if(!std::isfinite(initial)||!std::isfinite(final_norm)||!std::isfinite(*rel))
   throw std::runtime_error("PERF7 nonfinite scalar residual");
}

struct Perf4ScalarSpace {
 int n,ne,nbulk;const Cell* hc;const V* hx;const double* hd;const int* ho;const int* hg;
 Buf<Cell> cells;Buf<V> points;Buf<double> U,K,T,Dist,N,F,Num,Den,fixed;Buf<int> err,Off,ids;
 smp::Mat<double> M;std::unique_ptr<Perf4ScalarReduced> red[2];
 Perf4ScalarSpace(int n_,int ne_,const Cell*c,const V*x,const double*dist,const int*offsets,int ndist,const int*groups,int nb,smp::Desc graph,const double*staticv):
 n(n_),ne(ne_),nbulk(nb),hc(c),hx(x),hd(dist),ho(offsets),hg(groups),cells(ne,c),points(n,x),U(3*n),K(n),T(n),Dist(offsets?ndist:27*ne,dist),N(n),F(n),Num(n),Den(n),fixed(graph.nnz,staticv),err(1),Off(offsets?ne+1:0,offsets),ids(ne,groups),M(graph){}
};
static std::unique_ptr<Perf4ScalarSpace> perf4_scalar_space;
void perf4_reset_scalar(){perf4_scalar_space.reset();}
void perf4_scalar_device(int n,int ne,const Cell*c,const V*x,const double*u,const double*k,const double*tau,const double*dist,Params p,smp::Desc graph,int mode,int light,const int*offsets,int ndist,const double*fixed,smp::Desc reduced,const int*free,const int*map,const double*bc,double*y,double tol,int cap,int*it,double*rel,double*profile,double*auditH,double*auditF,double*auditM,double*auditR,const int*groups,int nbulk){
 if(mode<0||mode>1||!perf3_active||!groups||nbulk<0||nbulk>ne||!p.bf||(light!=1&&light!=3)||!fixed||!free||!map||!bc||!y||graph.n!=n||graph.m!=n||reduced.n<=0||reduced.m!=reduced.n||reduced.n>n||!std::isfinite(tol)||tol<=0||cap<1|| (offsets&&(ndist<=0||offsets[ne]!=ndist)))throw std::runtime_error("PERF4 scalar invalid input");
 if(bool(auditH)!=bool(auditF)||bool(auditH)!=bool(auditM)||bool(auditH)!=bool(auditR))throw std::runtime_error("PERF4 scalar incomplete audit buffers");
 perf3_check_mesh(n,ne,c,x);graph.v=nullptr;reduced.v=nullptr;std::fill_n(profile,12,0.);auto t=smp::Clock::now();
 if(!perf4_scalar_space)perf4_scalar_space=std::make_unique<Perf4ScalarSpace>(n,ne,c,x,dist,offsets,ndist,groups,nbulk,graph,fixed);
 auto&w=*perf4_scalar_space;
 if(w.n!=n||w.ne!=ne||w.nbulk!=nbulk||w.hc!=c||w.hx!=x||w.hd!=dist||w.ho!=offsets||w.hg!=groups||w.M.v.n!=graph.nnz)throw std::runtime_error("PERF4 scalar fixed inputs changed");
 if(!w.red[mode])w.red[mode]=std::make_unique<Perf4ScalarReduced>(reduced,n,free,map);auto&q=*w.red[mode];
 if(q.M.n!=reduced.n||q.M.v.n!=reduced.nnz)throw std::runtime_error("PERF4 scalar reduced graph changed");
 sync();profile[0]=smp::elapsed(t);t=smp::Clock::now();
 w.U.set(u);w.K.set(k);w.T.set(tau);w.F.set(nullptr);w.M.v.set(nullptr);w.err.set(nullptr);q.bad.set(nullptr);q.bc.set(bc);q.X.set(y);sync();profile[1]=smp::elapsed(t);
 Request r{};r.ne=ne;r.np=n;r.cells=w.cells.p;r.points=w.points.p;r.u=w.U.p;r.nut=w.N.p;r.k=w.K.p;r.p=p;r.err=w.err.p;perf3_attach(r);
 ScalarRequest s{r,w.T.p,w.Dist.p,view(w.M),w.F.p,w.Num.p,w.Den.p,mode,light,w.Off.p};
 t=smp::Clock::now();
#ifdef NODALS_SCALAR_DIRECT
 if(nbulk){if(p10(2)&&s.r.geo_cache){if(s.mode==0){RR(k10_kernel,nbulk,s,w.ids.p);}else{RR(tau10_kernel,nbulk,s,w.ids.p);}}else{RR(scalar_interior_kernel,nbulk,s,w.ids.p);}}sync();profile[2]=smp::elapsed(t);t=smp::Clock::now();
 if(ne>nbulk){RR(scalar_wall_kernel,ne-nbulk,s,w.ids.p+nbulk);}sync();profile[3]=smp::elapsed(t);
#else
 throw std::runtime_error("PERF4 scalar requires S3 direct reconstruction");
#endif
 int bad=0;w.err.get(&bad);if(bad)throw std::runtime_error("PERF4 scalar assembly failed");
 t=smp::Clock::now();g4b::launch_add(w.M.v.n,w.M.v.p,w.fixed.p);sync();profile[4]=smp::elapsed(t);
 t=smp::Clock::now();g4b::launch_reduce(q.M.n,w.M.view(),q.ids.p,q.map.p,q.M.r.p,q.M.v.p,q.bc.p,q.R.p,q.bad.p);RR(scalar_finish,q.M.n,q.M.view(),q.ids.p,w.F.p,q.R.p,q.D.p,q.bad.p);q.bad.get(&bad);if(bad)throw std::runtime_error("PERF4 scalar BC/diagonal failed");sync();profile[5]=smp::elapsed(t);
 if(auditH){w.M.v.get(auditH);w.F.get(auditF);q.M.v.get(auditM);q.R.get(auditR);}
 t=smp::Clock::now();p7_solve(q,tol,cap,it,rel);sync();profile[6]=smp::elapsed(t);t=smp::Clock::now();q.X.get(y);profile[7]=smp::elapsed(t);
 profile[8]=double(smp::peak_bytes);profile[9]=double(smp::live_bytes);
#ifdef __CUDACC__
 profile[10]=8.*(6.*n+reduced.n);profile[11]=8.*reduced.n+8.; // warm explicit field payload; excludes reductions and audits
#endif
}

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


extern "C" int rans_perf3_init(int n,int ne,const tet::Cell*c,const tet::V*x,int nnz,const int*rp,const int*ci,int mode,char*msg,int cap){try{
 if(rn::perf3_cache||n<=0||ne<=0||ne>INT_MAX/16||!c||!x||!rp||!ci||nnz<=0||(mode!=1&&mode!=2)||rp[0]!=0||rp[n]!=nnz)throw std::runtime_error("invalid PERF3 cache input or duplicate initialization");
 smp::reset_profile();auto off=rn::perf3_offsets(c,ne);rn::perf3_cache=std::make_unique<rn::Perf3Cache>(n,ne,c,x,nnz,rp,ci,mode,off);rn::perf3_active=true;return 0;
}catch(const std::exception&e){rn::perf3_active=false;rn::perf3_cache.reset();snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" double rans_perf3_bytes(){return rn::perf3_cache?rn::perf3_cache->bytes():0.;}
extern "C" int rans_perf3_enable(int mode){if(mode&&!rn::perf3_cache)return 1;rn::perf3_active=bool(mode);return 0;}


extern "C" int rans_perf4_static_set(int na,const double*a,int nb,const double*b,int ng,const double*bt,char*msg,int cap){try{
 if(rn::perf4_flow_static||!rn::perf3_cache||na<=0||nb<=0||ng<=0||!a||!b||!bt)throw std::runtime_error("PERF4 invalid static flow initialization");
 smp::reset_profile();rn::perf4_flow_static=std::make_unique<rn::Perf4FlowStatic>(na,a,nb,b,ng,bt);return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

extern "C" int rans_perf4_scalar(int n,int ne,const tet::Cell*c,const tet::V*x,const double*u,const double*k,const double*tau,const double*dist,tet::Params p,smp::Desc graph,int mode,int light,const int*offsets,int ndist,const double*fixed,smp::Desc reduced,const int*free,const int*map,const double*bc,double*y,double tol,int maxit,int*it,double*rel,double*profile,double*auditH,double*auditF,double*auditM,double*auditR,const int*groups,int nbulk,char*msg,int cap){try{
 smp::reset_profile();rn::perf4_scalar_device(n,ne,c,x,u,k,tau,dist,p,graph,mode,light,offsets,ndist,fixed,reduced,free,map,bc,y,tol,maxit,it,rel,profile,auditH,auditF,auditM,auditR,groups,nbulk);return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}


#include "perf5_abi.hpp"
namespace rn {
inline P5CSR p5csr(smp::Mat<double>&a){return {a.n,a.m,a.v.n,a.r.p,a.c.p,a.v.p};}
struct P5Fields {
 int kind9=0;bool fresh9=false,verified9=false;Buf<double> strain9{0};

 Buf<double>P,T,mass,den,weights,sum;Buf<int>wr,wf,inlet,count,bad;
 P5Fields(int n,const double*p,const double*tau,const double*m,const double*d,const int*rp,const int*fi,const double*wt,int ni,const int*in):P(n,p),T(n,tau),mass(n,m),den(n,d),weights(ni,wt),sum(1),wr(n+1,rp),wf(ni,fi),inlet(n,in),count(3),bad(1){}
};
static std::unique_ptr<P5Fields> p5fields;
void perf5_reset_fields(){p5fields.reset();}
inline P5Flow p5flow_view(){if(!flow_session||!perf4_flow_static)throw std::runtime_error("PERF5 needs initialized full flow and static matrices");auto&w=*flow_session;if(w.compact||w.variant0!=1||w.fast0<2)throw std::runtime_error("PERF5 requires full coupled variant 1");int d=-1;
#ifdef __CUDACC__
 ::ck(cudaGetDevice(&d));
#endif
 return {p5csr(w.A),p5csr(w.D),p5csr(w.G),p5csr(w.C),w.U.p,w.F.p,p5fields?p5fields->P.p:nullptr,d};}
RK void p5_wall_tau(int n,const WallState*W,const int*rp,const int*fi,const double*wt,const double*den,const int*in,double taui,double*T,int*bad){RLOOP(n){if(in[i]){T[i]=taui;continue;}if(rp[i]==rp[i+1])continue;double z=0;for(int j=rp[i];j<rp[i+1];j++)z+=wt[j]*log(fmax(W[fi[j]].omega,1e-8))/3.;double t=exp(-z/den[i]);if(!(t>0&&std::isfinite(t)))fail(bad);T[i]=t;}}
RK void p5_scalar_bc(int n,const int*map,const double*old,double*bc,int mode,double ki){RLOOP(n)bc[i]=map[i]<0?(mode==0?ki:old[i]):0.;}
RD void p5_count(int*p){
#ifdef __CUDA_ARCH__
 atomicAdd(p,1);
#else
 ++*p;
#endif
}
RK void p5_scalar_update(int n,const int*map,const double*x,const double*bc,double*old,double*diff,double*prev,int mode,double ur,int*cnt,int*bad){RLOOP(n){int j=map[i];double v=j>=0?x[j]:bc[i],o=old[i];if(!std::isfinite(v)||!std::isfinite(o)){fail(bad);continue;}if(mode==0){if(v<1e-12)p5_count(cnt);v=fmax(v,1e-12);}else{if(v<1e-8)p5_count(cnt);double lo=fmax(1e-8,o/2.),hi=fmin(1e4,o*2.);if(j>=0&&(v<lo||v>hi))p5_count(cnt+1);v=j>=0?fmin(fmax(v,lo),hi):bc[i];}diff[i]=v-o;prev[i]=o;old[i]=o+ur*diff[i];if(!std::isfinite(old[i]))fail(bad);}}
RK void p5_nut_update(int n,const double*num,const double*mass,double*N,double ur,int*bad){RLOOP(n){double a=num[i]/mass[i];N[i]+=ur*(a-N[i]);if(!(std::isfinite(N[i])&&N[i]>=0))fail(bad);}}
void p5_resident_scalar(int mode,Params p,double ki,double ur,double tol,int cap,int*it,double*rel,double*change,int*counts,double*profile){
 if(!p5fields||!flow_session||!perf4_scalar_space||mode<0||mode>1||!perf4_scalar_space->red[mode])throw std::runtime_error("PERF5 scalar workspace not initialized");auto&v=*flow_session;auto&w=*perf4_scalar_space;auto&q=*w.red[mode];auto&fs=*p5fields;double*old=mode==0?v.K.p:fs.T.p;std::fill_n(profile,8,0.);auto t=smp::Clock::now();
 w.F.set(nullptr);w.M.v.set(nullptr);w.err.set(nullptr);q.bad.set(nullptr);fs.bad.set(nullptr);fs.count.set(nullptr);RR(p5_scalar_bc,w.n,q.map.p,old,q.bc.p,mode,ki);RR(gather_vec,q.M.n,q.ids.p,old,q.X.p);sync();profile[0]=smp::elapsed(t);
 Request r{};r.ne=w.ne;r.np=w.n;r.cells=w.cells.p;r.points=w.points.p;r.u=v.U.p;r.nut=v.N.p;r.k=v.K.p;r.p=p;r.err=w.err.p;perf3_attach(r);ScalarRequest s{r,fs.T.p,w.Dist.p,view(w.M),w.F.p,w.Num.p,w.Den.p,mode,1,w.Off.p};
 t=smp::Clock::now();
#ifdef NODALS_SCALAR_DIRECT
 if(fs.kind9&&w.nbulk){
  if(fs.fresh9!=(mode==1))throw std::runtime_error("P9 scalar sequence");
  s.strain9=fs.strain9.p;s.verify9=mode==1&&!fs.verified9;
  if(mode==0){if(p10(2)){RR(k10_kernel,w.nbulk,s,w.ids.p);}else{RR(k9_kernel,w.nbulk,s,w.ids.p);}}
  else{if(p10(2)){RR(tau10_kernel,w.nbulk,s,w.ids.p);}else{RR(tau9_kernel,w.nbulk,s,w.ids.p);}fs.verified9=true;}
  fs.fresh9=mode==0;
 }else if(w.nbulk){if(p10(2)&&s.r.geo_cache){if(s.mode==0){RR(k10_kernel,w.nbulk,s,w.ids.p);}else{RR(tau10_kernel,w.nbulk,s,w.ids.p);}}else{RR(scalar_interior_kernel,w.nbulk,s,w.ids.p);}}
 sync();profile[1]=smp::elapsed(t);t=smp::Clock::now();if(w.ne>w.nbulk)RR(scalar_wall_kernel,w.ne-w.nbulk,s,w.ids.p+w.nbulk);sync();profile[2]=smp::elapsed(t);
#else
 throw std::runtime_error("PERF5 needs S3 split scalar kernels");
#endif
 int bad;w.err.get(&bad);if(bad)throw std::runtime_error("PERF5 resident scalar assembly failure");t=smp::Clock::now();g4b::launch_add(w.M.v.n,w.M.v.p,w.fixed.p);sync();profile[3]=smp::elapsed(t);
 t=smp::Clock::now();g4b::launch_reduce(q.M.n,w.M.view(),q.ids.p,q.map.p,q.M.r.p,q.M.v.p,q.bc.p,q.R.p,q.bad.p);RR(scalar_finish,q.M.n,q.M.view(),q.ids.p,w.F.p,q.R.p,q.D.p,q.bad.p);q.bad.get(&bad);if(bad)throw std::runtime_error("PERF5 scalar BC or diagonal failure");sync();profile[4]=smp::elapsed(t);
 t=smp::Clock::now();p7_solve(q,tol,cap,it,rel);sync();profile[5]=smp::elapsed(t);t=smp::Clock::now();
 RR(p5_scalar_update,w.n,q.map.p,q.X.p,q.bc.p,old,w.Num.p,w.Den.p,mode,ur,fs.count.p,fs.bad.p);*change=smp::norm(w.n,w.Num.p,fs.sum)/smp::norm(w.n,w.Den.p,fs.sum);fs.count.get(counts);fs.bad.get(&bad);if(bad||!std::isfinite(*change))throw std::runtime_error("PERF5 scalar field update failure");sync();profile[6]=smp::elapsed(t);profile[7]=double(smp::peak_bytes);
}
void p5_resident_nut(Params p,double ur,double*profile){if(!p5fields||!flow_session||!perf4_scalar_space)throw std::runtime_error("PERF5 nut workspace not initialized");auto&v=*flow_session;auto&w=*perf4_scalar_space;auto&fs=*p5fields;auto t=smp::Clock::now();w.Num.set(nullptr);w.err.set(nullptr);
 NutRequest r{w.n,w.cells.p,w.points.p,v.U.p,v.K.p,fs.T.p,w.Dist.p,w.Off.p,p,1,w.Num.p,nullptr,w.err.p};r.geo_cache=perf3_cache->geo.p;r.face_cache=perf3_cache->faces.p;r.face_cache_offsets=perf3_cache->offsets.p;if(p10(4)&&r.geo_cache&&(r.light==1||r.light==3)){RR(nut10_kernel,w.ne,r);}else{RR(nut_kernel,w.ne,r);}int bad;w.err.get(&bad);if(bad)throw std::runtime_error("PERF5 resident viscosity projection failed");sync();profile[0]=smp::elapsed(t);t=smp::Clock::now();RR(p5_nut_update,w.n,w.Num.p,fs.mass.p,v.N.p,ur,w.err.p);w.err.get(&bad);if(bad)throw std::runtime_error("PERF5 viscosity update failed");sync();profile[1]=smp::elapsed(t);profile[2]=double(smp::peak_bytes);
}
}
extern "C" int rans_perf5_view(P5Flow*out,char*msg,int cap){try{*out=rn::p5flow_view();return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_perf5_flow(const double*u,const double*nut,const double*k,tet::Params p,tet::WallState*states,double*times,P5Flow*out,char*msg,int cap){try{
 auto v=rn::p5flow_view();if((!u)!=bool(rn::p5fields)||(!u&&!v.p)|| (u&&(!nut||!k)))throw std::runtime_error("PERF5 invalid field ownership");smp::reset_profile();auto&w=*rn::flow_session;std::fill_n(times,12,0.);
 w.run(u,nut,k,p,nullptr,nullptr,states,1,-1,w.fast0,nullptr,times,nullptr,nullptr,nullptr,0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,false,true);*out=rn::p5flow_view();return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_perf5_fields_init(const double*u,const double*p,const double*k,const double*tau,const double*nut,const double*mass,const double*den,const int*rp,const int*fi,const double*weights,int ni,const int*in,char*msg,int cap){try{
 if(rn::p5fields||!rn::flow_session||!rn::perf4_scalar_space||!rn::perf4_scalar_space->red[0]||!rn::perf4_scalar_space->red[1])throw std::runtime_error("PERF5 requires two host-audited initial cycles");auto&w=*rn::flow_session;int n=w.n;if(rp[0]!=0||rp[n]!=ni||ni<0)throw std::runtime_error("PERF5 invalid wall plan");for(int i=0;i<n;i++)if(!(mass[i]>0)||rp[i]>rp[i+1]||(rp[i+1]>rp[i]&&!(den[i]>0)))throw std::runtime_error("PERF5 invalid lumped mass or wall incidence");for(int i=0;i<ni;i++)if(fi[i]<0||fi[i]>=w.W.n)throw std::runtime_error("PERF5 wall index out of range");
 smp::reset_profile();rn::p5fields=std::make_unique<rn::P5Fields>(n,p,tau,mass,den,rp,fi,weights,ni,in);auto&f9=*rn::p5fields;
 const char*env9=std::getenv("NODALS_S9");f9.kind9=env9?std::atoi(env9):0;
 if(f9.kind9==2)f9.strain9=smp::Buf<double>(2*w.ne);
 printf("PERF9_SCALAR kind=%d bytes=%d\n",f9.kind9,8*f9.strain9.n);fflush(stdout);
 w.U.set(u);w.K.set(k);w.N.set(nut);sync();return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_perf5_wall(double taui,double*host_tau,char*msg,int cap){try{if(!rn::p5fields)throw std::runtime_error("PERF5 fields missing");auto&fs=*rn::p5fields;auto&w=*rn::flow_session;fs.bad.set(nullptr);RR(rn::p5_wall_tau,w.n,w.W.p,fs.wr.p,fs.wf.p,fs.weights.p,fs.den.p,fs.inlet.p,taui,fs.T.p,fs.bad.p);int bad;fs.bad.get(&bad);if(bad)throw std::runtime_error("PERF5 wall tau failure");if(host_tau)fs.T.get(host_tau);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_perf5_scalar(int mode,tet::Params p,double ki,double ur,double tol,int cap,int*it,double*rel,double*change,int*counts,double*profile,char*msg,int sz){try{smp::reset_profile();rn::p5_resident_scalar(mode,p,ki,ur,tol,cap,it,rel,change,counts,profile);return 0;}catch(const std::exception&e){snprintf(msg,sz,"%s",e.what());return 1;}}
extern "C" int rans_perf5_nut(tet::Params p,double ur,double*profile,char*msg,int cap){try{smp::reset_profile();rn::p5_resident_nut(p,ur,profile);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int rans_perf5_download(double*u,double*p,double*k,double*tau,double*nut,char*msg,int cap){try{if(!rn::p5fields||!rn::flow_session)throw std::runtime_error("PERF5 fields missing");auto&w=*rn::flow_session;w.U.get(u);rn::p5fields->P.get(p);w.K.get(k);rn::p5fields->T.get(tau);w.N.get(nut);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

extern "C" int rans_perf7_fixed(int enabled){if(rn::perf4_scalar_space)return 1;rn::p7fixed=bool(enabled);return 0;}

extern "C" int rans_p8_reassemble(const smp::Desc*m,const int*uf,const int*fm,const double*bc,tet::Params p,char*msg,int cap){try{
 if(!rn::flow_session||!rn::perf4_flow_static||rn::p5fields)throw std::runtime_error("P8E bootstrap state");
 auto&w=*rn::flow_session;
 if(!w.direct){
  auto t=smp::Clock::now();auto bytes=smp::live_bytes;
  auto plan=std::make_unique<rn::Direct8>();auto&st=*rn::perf4_flow_static;
  plan->a.build(w.A,st.a,m[0],uf,fm,bc);plan->d.build(w.D,st.b,m[2],nullptr,fm,bc);plan->g.build(w.G,st.bt,m[3],uf,nullptr,nullptr);
  w.direct=std::move(plan);
  printf("PERF8_DIRECT bytes=%llu setup_s=%.7f\n",(unsigned long long)(smp::live_bytes-bytes),smp::elapsed(t));fflush(stdout);
 }
 double times[12]={};
 w.run(nullptr,nullptr,nullptr,p,nullptr,nullptr,nullptr,1,-1,w.fast0,nullptr,times,nullptr,nullptr,nullptr,0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,false,true);
 return 0;
}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
// Called once after production on the final resident fields. Only flow
// scratch is touched. Normal final-audit assembly clears and rebuilds it.
extern "C" int rans_probe9(tet::Params p,char*msg,int cap){
#ifdef __CUDACC__
 try{
  using namespace rn;
  if(!flow_session||!p5fields||!perf3_active||!perf3_cache||mode9())throw std::runtime_error("PERF9 probe state");
  auto&w=*flow_session;
  tet::Request r{w.ne,w.n,w.cells.p,w.points.p,w.U.p,w.N.p,w.K.p,p,view(w.A),view(w.B),view(w.D),view(w.G),view(w.C),w.F.p,w.W.p,w.err.p,1};
  r.fast_interior=w.fast0;r.bulk8_enabled=true;perf3_attach(r);
  int n=w.bulkids.n;if(!r.slot_cache||!r.geo_cache||!n)throw std::runtime_error("PERF9 probe slots");
  smp::Buf<double> out(n);std::vector<double> host(n);
  int modes[]={0,10,16,11,12,13,14,15};
  const char*names[]={"full_ABCD","loads","moments","arithmetic","addresses","synthetic_scatter","A_only","DGC_only"};
  struct Event9 {cudaEvent_t a;Event9(){::ck(cudaEventCreate(&a));}~Event9(){cudaEventDestroy(a);}} start,stop;
  std::vector<float> times[8];double sums[8]={};
  for(int rep=0;rep<9;rep++)for(int l=0;l<8;l++){
   int j=(l+3*rep)%8,k=modes[j];
   w.err.set(nullptr);
   if(k==0||k>=13){w.A.v.set(nullptr);w.D.v.set(nullptr);w.G.v.set(nullptr);w.C.v.set(nullptr);}
   ::ck(cudaEventRecord(start.a));
   ::ck(tet::launch9(k,r,w.bulkids.p,n,out.p));
   ::ck(cudaEventRecord(stop.a));::ck(cudaEventSynchronize(stop.a));
   float ms=0;::ck(cudaEventElapsedTime(&ms,start.a,stop.a));
   int bad=0;w.err.get(&bad);
   if(bad||!(ms>0))throw std::runtime_error("PERF9 diagnostic failure");
   if(rep)times[j].push_back(ms);
   if(rep==8&&(k==10||k==11||k==12||k==16)){
    out.get(host.data());for(double v:host)sums[j]+=std::abs(v);
    if(!(sums[j]>0&&std::isfinite(sums[j])))throw std::runtime_error("PERF9 invalid checksum");
   }
  }
  for(int j=0;j<8;j++){
   auto&v=times[j];printf("PERF9_PROBE %s %.12g",names[j],sums[j]);for(float f:v)printf(" %.6f",f);printf("\n");
  }
  fflush(stdout);return 0;
 }catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}
#else
 snprintf(msg,cap,"PERF9 probes require CUDA");return 1;
#endif
}
