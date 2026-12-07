#define main h1_reference_main
#include "main.cpp"
#undef main
#include "simple.hpp"
#include "h481_inlet.hpp"
#ifndef __CUDACC__
#include "bf2_wall.hpp"
#endif
#include <set>
#include <cstring>
#include <functional>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define KERNEL __global__
inline void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
#define IDX int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
#define RUN(fn,n,...) do{int count=(n);if(count){fn<<<(count+127)/128,128>>>(count,__VA_ARGS__);check(cudaGetLastError());}}while(0)
inline void sync(){check(cudaDeviceSynchronize());}
#else
#define KERNEL
#define IDX for(int i=0;i<n;i++)
#define RUN(fn,n,...) fn(n,__VA_ARGS__)
inline void sync(){}
#endif
HX_HD inline bool finite23(double x){
#ifdef __CUDA_ARCH__
 return isfinite(x);
#else
 return std::isfinite(x);
#endif
}
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
size_t allocated=0,allocations=0;
template<class T>struct Buf{
 int n;T*p;explicit Buf(int n_=0):n(n_),p(nullptr){if(n){
#ifdef __CUDACC__
 check(cudaMalloc((void**)&p,size_t(n)*sizeof(T)));
#else
 p=new T[n];
#endif
 allocated+=size_t(n)*sizeof(T);allocations++;}}
 explicit Buf(const std::vector<T>&v):Buf(int(v.size())){put(v);}
 Buf(const Buf&)=delete;Buf&operator=(const Buf&)=delete;
 ~Buf(){if(p){
#ifdef __CUDACC__
 cudaFree(p);
#else
 delete[]p;
#endif
 allocated-=size_t(n)*sizeof(T);}}
 void put(const std::vector<T>&v){if(int(v.size())!=n)throw std::runtime_error("size mismatch");if(n){
#ifdef __CUDACC__
 check(cudaMemcpy(p,v.data(),size_t(n)*sizeof(T),cudaMemcpyHostToDevice));
#else
 std::copy(v.begin(),v.end(),p);
#endif
 }}
 std::vector<T> get()const{std::vector<T>v(n);if(n){
#ifdef __CUDACC__
 check(cudaMemcpy(v.data(),p,size_t(n)*sizeof(T),cudaMemcpyDeviceToHost));
#else
 std::copy(p,p+n,v.begin());
#endif
 }return v;}
 void zero(){if(n){
#ifdef __CUDACC__
 check(cudaMemset(p,0,size_t(n)*sizeof(T)));
#else
 std::fill(p,p+n,T{});
#endif
 }}
 void copy(const Buf&v){if(n!=v.n)throw std::runtime_error("copy mismatch");if(n){
#ifdef __CUDACC__
 check(cudaMemcpyAsync(p,v.p,size_t(n)*sizeof(T),cudaMemcpyDeviceToDevice));
#else
 std::copy(v.p,v.p+n,p);
#endif
 }}
};
struct Pattern{int n=0,m=0;std::vector<int> r,c,rows,di;
 Pattern()=default;Pattern(const std::vector<std::vector<int>>&a,int m_):n(a.size()),m(m_),r(n+1),di(n,-1){for(int i=0;i<n;i++){for(int j:a[i]){if(j==i)di[i]=c.size();c.push_back(j);rows.push_back(i);}r[i+1]=c.size();}}
 explicit Pattern(const CSR&a):n(a.n),m(a.m),r(a.row),c(a.col),di(n,-1){for(int i=0;i<n;i++)for(int k=r[i];k<r[i+1];k++){rows.push_back(i);if(c[k]==i)di[i]=k;}}
 int find(int i,int j)const{auto a=c.begin()+r[i],b=c.begin()+r[i+1],p=std::lower_bound(a,b,j);return p!=b&&*p==j?int(p-c.begin()):-1;}
 Sparse sparse(const Vec&v)const{Sparse a(n);for(int i=0;i<n;i++)for(int k=r[i];k<r[i+1];k++)if(v[k]!=0)a[i][c[k]]=v[k];return a;}
};
Pattern trans(const Pattern&a){std::vector<std::vector<int>>v(a.m);for(int i=0;i<a.n;i++)for(int k=a.r[i];k<a.r[i+1];k++)v[a.c[k]].push_back(i);return Pattern(v,a.n);}
Pattern symbolic(const Pattern&a,const Pattern&b,const Pattern*extra=nullptr){if(a.m!=b.n)throw std::runtime_error("symbolic shape");std::vector<std::vector<int>>v(a.n);std::vector<int>mark(b.m,-1);for(int i=0;i<a.n;i++){auto add=[&](int j){if(mark[j]!=i){mark[j]=i;v[i].push_back(j);}};for(int k=a.r[i];k<a.r[i+1];k++){int j=a.c[k];for(int l=b.r[j];l<b.r[j+1];l++)add(b.c[l]);}if(extra)for(int k=extra->r[i];k<extra->r[i+1];k++)add(extra->c[k]);std::sort(v[i].begin(),v[i].end());}return Pattern(v,b.m);}
struct View{int n;const int*r,*c;double*v;};
HX_HD int lookup(View a,int i,int j){int l=a.r[i],h=a.r[i+1];while(l<h){int m=(l+h)/2;if(a.c[m]<j)l=m+1;else h=m;}return l<a.r[i+1]&&a.c[l]==j?l:-1;}
HX_HD void add_atomic(double*p,double v){
#ifdef __CUDA_ARCH__
 atomicAdd(p,v);
#else
 *p+=v;
#endif
}
HX_HD void fail(int*p){
#ifdef __CUDA_ARCH__
 atomicExch(p,1);
#else
 *p=1;
#endif
}
struct Mat{Pattern pat;Buf<int>r,c,rows,di;Buf<double>v,d;explicit Mat(Pattern a,bool target=false,bool diagonal=false):pat(std::move(a)),r(pat.r),c(pat.c),rows(target?pat.rows:std::vector<int>{}),di(diagonal?pat.di:std::vector<int>{}),v(pat.c.size()),d(diagonal?pat.n:0){v.zero();} View view()const{return {pat.n,r.p,c.p,v.p};}};
KERNEL void mv_k(int n,View a,const double*x,double*y,double alpha,double beta){IDX {double s=0;for(int k=a.r[i];k<a.r[i+1];k++)s+=a.v[k]*x[a.c[k]];y[i]=alpha*s+(beta==0?0:beta*y[i]);}}
void mv(const Mat&a,const Buf<double>&x,Buf<double>&y,double alpha=1,double beta=0){RUN(mv_k,a.pat.n,a.view(),x.p,y.p,alpha,beta);}
KERNEL void diag_k(int n,const int*di,const double*v,double*d,int*err){IDX {double x=di[i]<0?0:v[di[i]];if(!(x>0)||!finite23(x)){
#ifndef __CUDA_ARCH__
 if(!*err)std::cerr<<"H449_BAD_DIAGONAL row="<<i<<" value="<<x<<std::endl;
#endif
 fail(err);}d[i]=x;}}
KERNEL void product_k(int n,const int*row,const int*col,View a,View bt,const double*d,View extra,double*out){IDX {int r=row[i],c=col[i],j=a.r[r],k=bt.r[c];double s=0;while(j<a.r[r+1]&&k<bt.r[c+1]){int x=a.c[j],y=bt.c[k];if(x<y)j++;else if(x>y)k++;else{s+=a.v[j]*bt.v[k]/(d?d[x]:1.);j++;k++;}}if(extra.r){int z=lookup(extra,r,c);if(z>=0)s+=extra.v[z];}out[i]=s;}}
void multiply(Mat&out,const Mat&a,const Mat&bt,const Buf<double>*d=nullptr,const Mat*extra=nullptr){RUN(product_k,out.v.n,out.rows.p,out.c.p,a.view(),bt.view(),d?d->p:nullptr,extra?extra->view():View{0,nullptr,nullptr,nullptr},out.v.p);}
KERNEL void perm_k(int n,const int*map,const double*a,double*b){IDX {b[i]=a[map[i]];}}
std::vector<int> transpose_map(const Pattern&a,const Pattern&at){std::vector<int>v(at.c.size());for(int k=0;k<(int)v.size();k++){v[k]=a.find(at.c[k],at.rows[k]);if(v[k]<0)throw std::runtime_error("transpose missing");}return v;}
struct Coloring{std::vector<int>off;std::unique_ptr<Buf<int>>ids;explicit Coloring(const Pattern&p){std::vector<int>colors(p.n,-1),mark(p.n,-1);int nc=0;for(int i=0;i<p.n;i++){for(int k=p.r[i];k<p.r[i+1];k++){int j=p.c[k];if(j!=i&&colors[j]>=0)mark[colors[j]]=i;}int c=0;while(mark[c]==i)c++;colors[i]=c;nc=std::max(nc,c+1);}std::vector<std::vector<int>>groups(nc);for(int i=0;i<p.n;i++)groups[colors[i]].push_back(i);std::vector<int>flat;off.push_back(0);for(auto&g:groups){flat.insert(flat.end(),g.begin(),g.end());off.push_back(flat.size());}for(int i=0;i<p.n;i++)for(int k=p.r[i];k<p.r[i+1];k++)if(p.c[k]!=i&&colors[i]==colors[p.c[k]])throw std::runtime_error("invalid persistent coloring");ids=std::make_unique<Buf<int>>(flat);}};
KERNEL void gs23_k(int n,const int*ids,View a,const double*d,const double*b,double*x,double damp){IDX {int r=ids[i];double s=b[r];for(int k=a.r[r];k<a.r[r+1];k++)s-=a.v[k]*x[a.c[k]];x[r]+=damp*s/d[r];}}
void sweep(const Mat&a,const Coloring&c,const Buf<double>&b,Buf<double>&x,bool back,double damp=1){int nc=c.off.size()-1;for(int i=0;i<nc;i++){int j=back?nc-i-1:i;RUN(gs23_k,c.off[j+1]-c.off[j],c.ids->p+c.off[j],a.view(),a.d.p,b.p,x.p,damp);}}
KERNEL void axpy23_k(int n,double*y,const double*x,double a){IDX {y[i]+=a*x[i];}}
KERNEL void corr23_k(int n,double*y,const double*x,const double*d,double a){IDX {y[i]-=a*x[i]/d[i];}}
KERNEL void relax23_k(int n,double*x,const double*old,double a){IDX {x[i]=a*x[i]+(1-a)*old[i];}}
KERNEL void norm23_k(int n,const double*x,double*out){
#ifdef __CUDA_ARCH__
 __shared__ double sh[128];int i=blockIdx.x*blockDim.x+threadIdx.x,t=threadIdx.x;sh[t]=i<n?x[i]*x[i]:0;__syncthreads();for(int k=64;k;k/=2){if(t<k)sh[t]+=sh[t+k];__syncthreads();}if(!t)atomicAdd(out,sh[0]);
#else
 for(int i=0;i<n;i++)*out+=x[i]*x[i];
#endif
}
double norm(const Buf<double>&x,Buf<double>&sum){sum.zero();RUN(norm23_k,x.n,x.p,sum.p);return sqrt(sum.get()[0]);}
KERNEL void chol_k(int n,View a,double*L,int*err){IDX {if(i==0){for(int r=0;r<a.n;r++)for(int c=0;c<=r;c++){int k=lookup(a,r,c);double v=k<0?0:a.v[k];for(int j=0;j<c;j++)v-=L[r*a.n+j]*L[c*a.n+j];if(r==c){if(!(v>0)||!finite23(v)){fail(err);return;}L[r*a.n+c]=sqrt(v);}else L[r*a.n+c]=v/L[c*a.n+c];}}}}
KERNEL void coarse23_k(int n,int m,const double*L,const double*b,double*x){IDX {if(i==0){for(int r=0;r<m;r++){double s=b[r];for(int c=0;c<r;c++)s-=L[r*m+c]*x[c];x[r]=s/L[r*m+r];}for(int r=m-1;r>=0;r--){double s=x[r];for(int c=r+1;c<m;c++)s-=L[c*m+r]*x[c];x[r]=s/L[r*m+r];}}}}
struct MG{Mat&A;Buf<double>rhs,x,r,L;std::unique_ptr<Coloring>colors;std::unique_ptr<Mat>P,R,T,Tt,Ac;std::unique_ptr<Buf<int>>tmap;std::unique_ptr<MG>child;
 MG(Mat&a,const AMG&seed):A(a),rhs(a.pat.n),x(a.pat.n),r(a.pat.n),L(seed.child?0:a.pat.n*a.pat.n){if(seed.child){colors=std::make_unique<Coloring>(A.pat);P=std::make_unique<Mat>(Pattern(seed.P));P->v.put(seed.P.val);R=std::make_unique<Mat>(Pattern(seed.R));R->v.put(seed.R.val);T=std::make_unique<Mat>(symbolic(A.pat,P->pat),true,false);Tt=std::make_unique<Mat>(trans(T->pat));tmap=std::make_unique<Buf<int>>(transpose_map(T->pat,Tt->pat));Ac=std::make_unique<Mat>(symbolic(R->pat,T->pat),true,true);child=std::make_unique<MG>(*Ac,*seed.child);}else if(A.pat.n>24)throw std::runtime_error("large coarse solve forbidden");}
 void refresh(Buf<int>&err){RUN(diag_k,A.pat.n,A.di.p,A.v.p,A.d.p,err.p);if(child){multiply(*T,A,*R);RUN(perm_k,Tt->v.n,tmap->p,T->v.p,Tt->v.p);multiply(*Ac,*R,*Tt);child->refresh(err);}else{RUN(chol_k,1,A.view(),L.p,err.p);}}
 void cycle(){if(!child){RUN(coarse23_k,1,A.pat.n,L.p,rhs.p,x.p);return;}x.zero();sweep(A,*colors,rhs,x,false);r.copy(rhs);mv(A,x,r,-1,1);mv(*R,r,child->rhs);child->cycle();mv(*P,child->x,x,1,1);sweep(A,*colors,rhs,x,true);}
};
struct Cell{int node[8],id[24];};
#ifndef __CUDACC__
inline bool skew_momentum=false;
inline double h483_tau_scale=1.,h483_pspg_tau_scale=1.;
inline double graddiv_gamma=0.;
inline double vms_graddiv_scale=1.;
inline double bf2_vms_graddiv_scale=1.;
inline double bf2_graddiv_gamma=0.;
inline bool graddiv_projected=false;
struct FrozenSchurMode {double gamma=0.; double m[24]{};};
inline std::vector<FrozenSchurMode> frozen_schur_modes;
inline void load_frozen_schur(const Mesh& mesh){
 const char* path=std::getenv("FROZEN_SCHUR_MODES");if(!path)return;
 if(!bf2_on)throw std::runtime_error("local Schur modes require BF2");
 std::ifstream f(path);int n;if(!(f>>n)||n<1||n>(int)mesh.h.size())throw std::runtime_error("bad Schur mode file");
 frozen_schur_modes.resize(mesh.h.size());int wallcells=0;
 for(int k=0;k<n;k++){int e;double gamma;if(!(f>>e>>gamma)||e<0||e>=(int)mesh.h.size()||!std::isfinite(gamma)||gamma<=0||frozen_schur_modes[e].gamma>0||bf2_faces[e].size()!=1)throw std::runtime_error("bad Schur cell/mode");auto& mode=frozen_schur_modes[e];mode.gamma=gamma;for(double&v:mode.m)if(!(f>>v)||!std::isfinite(v))throw std::runtime_error("bad Schur moment");wallcells++;}
 if(wallcells!=(int)bf2_lookup.size())throw std::runtime_error("incomplete Schur wall cell coverage");
 std::cout<<"H451_FROZEN_SCHUR wallcells="<<wallcells<<" rank_per_cell=1 frozen=1\n";
}

#endif
HX_HD double h483_host_pspg(){
#ifdef __CUDACC__
 return 1.;
#else
 return h483_pspg_tau_scale;
#endif
}
HX_HD double skew_half(){
#ifdef __CUDACC__
 return 0.;
#else
 return skew_momentum?.5:0.;
#endif
}
HX_HD double scaled_tc(double tc){
#ifdef __CUDACC__
 return tc;
#else
 return vms_graddiv_scale*tc;
#endif
}
HX_HD double extra_graddiv(){
#ifdef __CUDACC__
 return 0.;
#else
 return graddiv_projected?0.:graddiv_gamma;
#endif
}
struct QuadData{Q q;V wind,gn;double w,tm,tc,nu,nd,divwind;};
HX_HD double qp23(int n,int i){return n==2?(i?0.5773502691896258:-0.5773502691896258):(i==0?-.774596669241483377:(i==1?0:.774596669241483377));}
HX_HD double qw23(int n,int i){return n==2?1.:(i==1?8./9:5./9);}
HX_HD double point3(int i){return i==0?-.774596669241483377:(i==1?0:.774596669241483377);}
HX_HD double weight3(int i){return i==1?8./9:5./9;}
HX_HD bool quadrature23(const Cell&e,const V*points,const double*u,int k,double nu,QuadData&d,const double*nut,int nq,bool split){V X[8];for(int j=0;j<8;j++)X[j]=points[e.node[j]];int a=k/(nq*nq),b=(k/nq)%nq,c=k%nq;if(!geometry(X,{{qp23(nq,a),qp23(nq,b),qp23(nq,c)}},d.q))return false;d.wind=V{};d.divwind=0;for(int j=0;j<8;j++)for(int c0=0;c0<3;c0++)if(e.id[c0*8+j]>=0){d.wind[c0]+=d.q.N[j]*u[e.id[c0*8+j]];d.divwind+=d.q.grad[j][c0]*u[e.id[c0*8+j]];}d.w=qw23(nq,a)*qw23(nq,b)*qw23(nq,c)*d.q.det;d.gn=V{};double nt=0; if(nut)for(int j=0;j<8;j++){nt+=d.q.N[j]*nut[e.node[j]];for(int a0=0;a0<3;a0++)d.gn[a0]+=d.q.grad[j][a0]*nut[e.node[j]];}d.nu=nu+nt;d.nd=split?nt:d.nu;stabilization(d.q,d.wind,d.nu,false,d.tm,d.tc);return finite23(d.tm)&&finite23(d.tc);}
HX_HD void entry23(const Cell&e,const QuadData*qd,int k,int nq,View A,View D,View C,int*err){int i,j,r,c;View mat;double val=0;
 if(k<576){int ii=k/24,jj=k%24,a=ii/8,b=jj/8;i=ii%8;j=jj%8;r=e.id[ii];c=e.id[jj];mat=A;if(r<0||c<0)return;for(int t=0;t<nq*nq*nq;t++){const auto&d=qd[t];const auto&q=d.q;double v=d.nd*(q.grad[i][b]*q.grad[j][a]-(2./3)*q.grad[i][a]*q.grad[j][b])+(scaled_tc(d.tc)+extra_graddiv())*q.grad[i][a]*q.grad[j][b];if(a==b)v+=d.nd*dot(q.grad[i],q.grad[j])+q.N[i]*(dot(d.wind,q.grad[j])+skew_half()*d.divwind*q.N[j]);val+=d.w*v;}}
 else if(k<768){int l=k-576;i=l/24;int jj=l%24,b=jj/8;j=jj%8;r=e.node[i];c=e.id[jj];mat=D;if(c<0)return;for(int t=0;t<nq*nq*nq;t++){const auto&d=qd[t];const auto&q=d.q;double lap=q.H[j][0][0]+q.H[j][1][1]+q.H[j][2][2],adv=dot(d.wind,q.grad[j])+skew_half()*d.divwind*q.N[j],ee=0;for(int a=0;a<3;a++)ee+=q.grad[i][a]*(-(d.nu/3)*q.H[j][a][b]+(a==b?adv-d.nu*lap-dot(q.grad[j],d.gn):0)-q.grad[j][a]*d.gn[b]+(2./3)*q.grad[j][b]*d.gn[a]);val-=d.w*d.tm*h483_host_pspg()*ee;}}
 else {int l=k-768;i=l/8;j=l%8;r=e.node[i];c=e.node[j];mat=C;for(int t=0;t<nq*nq*nq;t++){const auto&d=qd[t];val+=d.w*d.tm*h483_host_pspg()*dot(d.q.grad[i],d.q.grad[j]);}}
 int idx=lookup(mat,r,c);if(idx<0){fail(err);return;}add_atomic(mat.v+idx,val);
}
#ifdef __CUDACC__
__global__ void assembly23_k(int n,const Cell*cells,const V*points,const double*u,double nu,View A,View D,View C,int*err,const double*nut,int nq,bool split,const double*direct=nullptr){int e=blockIdx.x,t=threadIdx.x;if(e>=n)return;__shared__ QuadData qd[27];__shared__ int bad;if(!t)bad=0;__syncthreads();if(t<nq*nq*nq&&!quadrature23(cells[e],points,u,t,nu,qd[t],nut,nq,split))atomicExch(&bad,1);__syncthreads();if(bad){if(!t)fail(err);return;}if(direct&&t<nq*nq*nq)qd[t].nd=direct[e*nq*nq*nq+t]+(split?0:nu);__syncthreads();for(int k=t;k<832;k+=blockDim.x)entry23(cells[e],qd,k,nq,A,D,C,err);}
#else
void assembly_bf2_cell(const Cell&e,const V*points,const double*u,double nu,View A,View D,View C,int*err,const double*nut,int nq,bool split,const double*direct){
 V X[8];for(int j=0;j<8;j++)X[j]=points[e.node[j]];auto& faces=bf2_for(e.node);double aa[24][24]{},dd[8][24]{},cc[8][8]{};
 for(int k=0;k<nq*nq*nq;k++){QuadData d;if(!quadrature23(e,points,u,k,nu,d,nut,nq,split)){fail(err);return;}V r{{qp23(nq,k/(nq*nq)),qp23(nq,k/nq%nq),qp23(nq,k%nq)}};BF2Basis b[24];bf2_basis(X,d.q,r,faces,b);d.wind=V{};d.divwind=0;for(int j=0;j<24;j++)if(e.id[j]>=0){for(int a=0;a<3;a++)d.wind[a]+=b[j].val[a]*u[e.id[j]];d.divwind+=b[j].div*u[e.id[j]];}stabilization(d.q,d.wind,d.nu,false,d.tm,d.tc);if(direct)d.nd=direct[k]+(split?0:nu);
 for(int j=0;j<24;j++){V adv{},strong=bf2_strong(b[j],d.wind,d.nu,d.gn);for(int a=0;a<3;a++)for(int l=0;l<3;l++)adv[a]+=b[j].g[a][l]*d.wind[l];for(int a=0;a<3;a++){double z=skew_half()*d.divwind*b[j].val[a];adv[a]+=z;strong[a]+=z;}for(int i=0;i<24;i++)aa[i][j]+=d.w*(d.nd*bf2_visc(b[i],b[j])+(bf2_vms_graddiv_scale*d.tc+(graddiv_projected?0.:bf2_graddiv_gamma))*b[i].div*b[j].div+dot(b[i].val,adv));for(int i=0;i<8;i++)dd[i][j]-=d.w*d.tm*h483_host_pspg()*dot(d.q.grad[i],strong);}
 for(int i=0;i<8;i++)for(int j=0;j<8;j++)cc[i][j]+=d.w*d.tm*h483_host_pspg()*dot(d.q.grad[i],d.q.grad[j]);}
 for(int i=0;i<24;i++)if(e.id[i]>=0)for(int j=0;j<24;j++)if(e.id[j]>=0)add_atomic(A.v+lookup(A,e.id[i],e.id[j]),aa[i][j]);for(int i=0;i<8;i++){for(int j=0;j<24;j++)if(e.id[j]>=0)add_atomic(D.v+lookup(D,e.node[i],e.id[j]),dd[i][j]);for(int j=0;j<8;j++)add_atomic(C.v+lookup(C,e.node[i],e.node[j]),cc[i][j]);}
}
// H461 CPU: full strong momentum residual, consistent with existing PSPG viscosity model.
inline bool momentum_supg(){return std::getenv("MOMENTUM_SUPG")!=nullptr;}
void supg_momentum_cpu(int n,const Cell*cells,const V*points,const double*u,double nu,View A,View G,int*err,const double*nut,int nq,bool split){
 for(int e=0;e<n;e++){
  const Cell&cell=cells[e]; V X[8];for(int j=0;j<8;j++)X[j]=points[cell.node[j]];auto&faces=bf2_for(cell.node);
  double aa[24][24]{},gg[24][8]{};
  for(int k=0;k<nq*nq*nq;k++){
   QuadData d;if(!quadrature23(cell,points,u,k,nu,d,nut,nq,split)){fail(err);return;}
   V r{{qp23(nq,k/(nq*nq)),qp23(nq,k/nq%nq),qp23(nq,k%nq)}}; BF2Basis b[24];bf2_basis(X,d.q,r,faces,b);
   d.wind=V{};d.divwind=0.;for(int j=0;j<24;j++)if(cell.id[j]>=0){for(int a=0;a<3;a++)d.wind[a]+=b[j].val[a]*u[cell.id[j]];d.divwind+=b[j].div*u[cell.id[j]];}
   stabilization(d.q,d.wind,d.nu,false,d.tm,d.tc);
   V stream[24]{},strong[24]{};
   for(int j=0;j<24;j++){strong[j]=bf2_strong(b[j],d.wind,d.nu,d.gn);for(int a=0;a<3;a++){for(int l=0;l<3;l++)stream[j][a]+=b[j].g[a][l]*d.wind[l];strong[j][a]+=skew_half()*d.divwind*b[j].val[a];}}
   double w=d.w*d.tm*h483_tau_scale;
   for(int i=0;i<24;i++)if(cell.id[i]>=0){for(int j=0;j<24;j++)if(cell.id[j]>=0)aa[i][j]+=w*dot(stream[i],strong[j]);for(int j=0;j<8;j++)gg[i][j]+=w*dot(stream[i],d.q.grad[j]);}
  }
  for(int i=0;i<24;i++)if(cell.id[i]>=0){for(int j=0;j<24;j++)if(cell.id[j]>=0){int idx=lookup(A,cell.id[i],cell.id[j]);if(idx<0){fail(err);return;}add_atomic(A.v+idx,aa[i][j]);}for(int j=0;j<8;j++){int idx=lookup(G,cell.id[i],cell.node[j]);if(idx<0){fail(err);return;}add_atomic(G.v+idx,gg[i][j]);}}
 }
}
// Cell-local L2 projection of divergence onto auxiliary DG0 (Farrell et al. eq. 2.7 with P0).
void projected_graddiv_cell(const Cell&e,const V*points,View A,int*err){
 const double gamma=bf2_for(e.node).empty()?graddiv_gamma:bf2_graddiv_gamma;
 if(!graddiv_projected||gamma==0.)return;
 V X[8];for(int j=0;j<8;j++)X[j]=points[e.node[j]];auto&faces=bf2_for(e.node);double Vcell=0,divmoment[24]{};
 for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){Q q;V r{{qp23(3,a),qp23(3,b),qp23(3,c)}};if(!geometry(X,r,q)){fail(err);return;}double w=q.det*qw23(3,a)*qw23(3,b)*qw23(3,c);Vcell+=w;BF2Basis bs[24];bf2_basis(X,q,r,faces,bs);for(int i=0;i<24;i++)divmoment[i]+=w*bs[i].div;}
 for(int i=0;i<24;i++)if(e.id[i]>=0)for(int j=0;j<24;j++)if(e.id[j]>=0){int k=lookup(A,e.id[i],e.id[j]);if(k<0){fail(err);return;}add_atomic(A.v+k,gamma*divmoment[i]*divmoment[j]/Vcell);}
}
void assembly23_k(int n,const Cell*cells,const V*points,const double*u,double nu,View A,View D,View C,int*err,const double*nut,int nq,bool split,const double*direct=nullptr){for(int e=0;e<n;e++){projected_graddiv_cell(cells[e],points,A,err);if(!frozen_schur_modes.empty()){auto&mode=frozen_schur_modes[e];if(mode.gamma>0)for(int i=0;i<24;i++)if(cells[e].id[i]>=0)for(int j=0;j<24;j++)if(cells[e].id[j]>=0){int k=lookup(A,cells[e].id[i],cells[e].id[j]);if(k<0){fail(err);return;}add_atomic(A.v+k,mode.gamma*mode.m[i]*mode.m[j]);}}if(!bf2_for(cells[e].node).empty()){assembly_bf2_cell(cells[e],points,u,nu,A,D,C,err,nut,nq,split,direct?direct+e*nq*nq*nq:nullptr);continue;}QuadData qd[27];for(int t=0;t<nq*nq*nq;t++)if(!quadrature23(cells[e],points,u,t,nu,qd[t],nut,nq,split)){fail(err);return;}if(direct)for(int t=0;t<nq*nq*nq;t++)qd[t].nd=direct[e*nq*nq*nq+t]+(split?0:nu);for(int k=0;k<832;k++)entry23(cells[e],qd,k,nq,A,D,C,err);}}
#endif
inline bool h473_cache(){return std::getenv("H473_CACHE_STATIC")!=nullptr;}
inline bool h473_mixed(){return std::getenv("H473_MIXED")!=nullptr;}
struct Setup{Pattern A,B,G,C;std::vector<Cell>cells;Vec a0,b,g,f;double volume=0,detmin=1e100;int nv,np;explicit Setup(Solver&s,bool split=false):nv(s.nv),np(s.N){std::vector<std::vector<int>>adj(np),ar(nv),br(np);for(auto h:s.m.h)for(int i:h)for(int j:h)adj[i].push_back(j);for(int i=0;i<np;i++){auto&v=adj[i];std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());for(int c=0;c<3;c++)for(int j:v)if(s.ids[c*np+j]>=0)br[i].push_back(s.ids[c*np+j]);for(int a=0;a<3;a++)if(s.ids[a*np+i]>=0)ar[s.ids[a*np+i]]=br[i];}A=Pattern(ar,nv);B=Pattern(br,nv);G=trans(B);C=Pattern(adj,np);a0.resize(A.c.size());b.resize(B.c.size());g.resize(np);f.resize(nv);cells.resize(s.m.h.size());for(int e=0;e<(int)cells.size();e++){auto&cell=cells[e];auto h=s.m.h[e];V X[8];for(int i=0;i<8;i++){cell.node[i]=h[i];X[i]=s.m.x[h[i]];for(int a=0;a<3;a++)cell.id[8*a+i]=s.ids[a*np+h[i]];}Local L;for(int a=0;a<3;a++)for(int j=0;j<3;j++)for(int c=0;c<3;c++){Q q;if(!geometry(X,{{gp[a],gp[j],gp[c]}},q))throw std::runtime_error("bad cell Jacobian");double w=gw[a]*gw[j]*gw[c]*q.det;volume+=w;detmin=std::min(detmin,q.det);
#ifndef __CUDACC__
if(!bf2_for(cell.node).empty()){BF2Basis b[24];bf2_basis(X,q,{{gp[a],gp[j],gp[c]}},bf2_for(cell.node),b);for(int i=0;i<8;i++)for(int k=0;k<24;k++)L.B[i][k]-=w*q.N[i]*b[k].div;if(split)for(int i=0;i<24;i++)for(int k=0;k<24;k++)L.H[i][k]+=w*(s.nu*bf2_visc(b[i],b[k])+(h473_cache()?bf2_graddiv_gamma*b[i].div*b[k].div:0.));continue;}
#endif
for(int i=0;i<8;i++)for(int k=0;k<8;k++)for(int d=0;d<3;d++)L.B[i][8*d+k]-=w*q.N[i]*q.grad[k][d];if(split)for(int i=0;i<8;i++)for(int j0=0;j0<8;j0++)for(int a0=0;a0<3;a0++)for(int b0=0;b0<3;b0++)L.H[8*a0+i][8*b0+j0]+=w*(s.nu*(q.grad[i][b0]*q.grad[j0][a0]-(2./3)*q.grad[i][a0]*q.grad[j0][b0]+(a0==b0?dot(q.grad[i],q.grad[j0]):0))+(h473_cache()?extra_graddiv()*q.grad[i][a0]*q.grad[j0][b0]:0.));}for(auto face:s.faces[e])if(face.tag==1)for(int a=0;a<3;a++)for(int j=0;j<3;j++){V r{};r[face.axis]=face.sign;r[(face.axis+1)%3]=gp[a];r[(face.axis+2)%3]=gp[j];Q q;if(!geometry(X,r,q))throw std::runtime_error("bad face Jacobian");V n;for(int d=0;d<3;d++)n[d]=face.sign*q.I[face.axis][d];double len=sqrt(dot(n,n));for(int d=0;d<3;d++)n[d]/=len;
#ifndef __CUDACC__
if(!bf2_for(cell.node).empty()){BF2Basis b[24];bf2_basis(X,q,r,bf2_for(cell.node),b);double w=gw[a]*gw[j]*q.det*len;V ud=h481_velocity(h481_inlet,q.x,s.inletVelocity);double beta=fmax(0.,-dot(ud,n));for(int i=0;i<8;i++){L.rhs[24+i]+=w*q.N[i]*dot(ud,n);for(int k=0;k<24;k++)L.B[i][k]+=w*q.N[i]*dot(b[k].val,n);}for(int i=0;i<24;i++){auto ti=bf2_traction(b[i],n);L.rhs[i]+=w*(beta*dot(b[i].val,ud)+s.nu*dot(ti,ud));for(int k=0;k<24;k++)L.H[i][k]+=w*(s.nu*(dot(b[k].val,ti)-dot(b[i].val,bf2_traction(b[k],n)))+beta*dot(b[i].val,b[k].val));}continue;}
#endif
inlet(L,q,n,h481_velocity(h481_inlet,q.x,s.inletVelocity),s.nu,gw[a]*gw[j]*q.det*len);}for(int i=0;i<8;i++){g[h[i]]+=L.rhs[24+i];for(int j=0;j<24;j++)if(cell.id[j]>=0)b[B.find(h[i],cell.id[j])]+=L.B[i][j];}for(int i=0;i<24;i++)if(cell.id[i]>=0){f[cell.id[i]]+=L.rhs[i];for(int j=0;j<24;j++)if(cell.id[j]>=0)a0[A.find(cell.id[i],cell.id[j])]+=L.H[i][j];}}
 }};
KERNEL void fixed_k(int n,const int*ids,const double*v,double*out){IDX {out[ids[i]]=v[i];}}
std::vector<int> nonzero_ids(const Vec&v){std::vector<int>a;for(int i=0;i<(int)v.size();i++)if(v[i]!=0)a.push_back(i);return a;}
Vec nonzero_vals(const Vec&v){Vec a;for(double x:v)if(x!=0)a.push_back(x);return a;}
struct InFace34{int owner,axis,sign;};
std::vector<InFace34> inletfaces34(const Mesh&m){std::vector<InFace34> v;for(auto f:m.f)if(f.tag==1)v.push_back({f.owner,f.axis,f.sign});return v;}
KERNEL void inlet34_k(int n,const InFace34*faces,const Cell*cells,const V*points,const double*nut,int nq,V uniform,H481Inlet profile,View A,double*f,int*err){IDX {int face=i/600,z=i%600;auto F=faces[face];auto e=cells[F.owner];V X[8];for(int j=0;j<8;j++)X[j]=points[e.node[j]];int ii=z<576?z/24:z-576;int jj=z%24;int a=ii/8,b=jj/8,h=ii%8,k=jj%8;int row=e.id[ii],col=e.id[jj];if(row<0||(z<576&&col<0)){}else{double v=0;for(int l=0;l<nq;l++)for(int m=0;m<nq;m++){V r{};r[F.axis]=F.sign;r[(F.axis+1)%3]=qp23(nq,l);r[(F.axis+2)%3]=qp23(nq,m);Q q;if(!geometry(X,r,q)){fail(err);continue;}V normal;for(int d=0;d<3;d++)normal[d]=F.sign*q.I[F.axis][d];double len=sqrt(dot(normal,normal));for(int d=0;d<3;d++)normal[d]/=len;double nt=0;for(int j=0;j<8;j++)nt+=q.N[j]*nut[e.node[j]];double w=qw23(nq,l)*qw23(nq,m)*q.det*len*nt;V ud=h481_velocity(profile,q.x,uniform);
#ifndef __CUDACC__
if(!bf2_for(e.node).empty()){BF2Basis bs[24];bf2_basis(X,q,r,bf2_for(e.node),bs);auto ti=bf2_traction(bs[ii],normal);if(z<576)v+=w*(dot(bs[jj].val,ti)-dot(bs[ii].val,bf2_traction(bs[jj],normal)));else v+=w*dot(ti,ud);continue;}
#endif
if(z<576)v+=w*(q.N[k]*traction(q,h,b,a,normal)-q.N[h]*traction(q,k,a,b,normal));else for(int d=0;d<3;d++)v+=w*traction(q,h,d,a,normal)*ud[d];}
if(z<576){int loc=lookup(A,row,col);if(loc<0)fail(err);else add_atomic(A.v+loc,v);}else add_atomic(f+row,v);}}}
#ifndef __CUDACC__
#include "h470_hook.hpp"
#endif
// H492: this condition is fixed for the lifetime of a native PCD process.
inline bool h492_skip_legacy(){
#ifdef __CUDACC__
 return false;
#else
 return std::getenv("H476_SKIP_LEGACY_SCHUR")&&std::getenv("PCD_FAST")&&std::getenv("PCD_PIPE");
#endif
}
struct Persistent{Solver&s;Options o;Setup setup;Mat A,B,G,D,C,S;Buf<Cell>cells;Buf<V>points;Buf<int>A0ids;Buf<double>A0,G0,u,p,oldU,oldP,f,g,ru,rp,tmp,sum;Buf<int>err;Coloring color;std::unique_ptr<MG>mg;Buf<double> baseF;Buf<InFace34> inletFaces;std::function<void()> wall_hook;const double*nut34=nullptr;const double*directNut34=nullptr;int nq34=3;bool split34=false;double bn0,bn1;int refreshes=0;double assemblySec=0,refreshSec=0,solveSec=0,initSec=0;
 Persistent(Solver&s_,Options o_,const Vec&wind,int nq=3,bool split=false):s(s_),o(o_),setup(s,split),A(setup.A,false,true),B(setup.B),G(setup.G),D(setup.B),C(setup.C),S(h492_skip_legacy()?Pattern{}:symbolic(setup.B,setup.G,&setup.C),true,true),cells(setup.cells),points(s.m.x),A0ids(nonzero_ids(setup.a0)),A0(nonzero_vals(setup.a0)),G0(G.v.n),u(s.nv),p(s.N),oldU(s.nv),oldP(s.N),f(setup.f),g(setup.g),ru(s.nv),rp(s.N),tmp(s.nv),sum(1),err(1),color(h492_skip_legacy()?Pattern{}:A.pat),baseF(split?setup.f:Vec{}),inletFaces(split?inletfaces34(s.m):std::vector<InFace34>{}),nq34(nq),split34(split){B.v.put(setup.b);auto map=transpose_map(B.pat,G.pat);Vec gv(map.size());for(int k=0;k<(int)map.size();k++)gv[k]=setup.b[map[k]];G.v.put(gv);G0.copy(G.v);u.put(Vec(wind.begin(),wind.begin()+s.nv));p.put(Vec(wind.begin()+s.nv,wind.end()));bn0=std::max(norm(f,sum),1e-30);bn1=std::max(norm(g,sum),1e-30);if(!h492_skip_legacy()){assemble();auto t=Clock::now();AMG seed(S.pat.sparse(S.v.get()),o.smooth,true);mg=std::make_unique<MG>(S,seed);std::cout<<"H23_HIERARCHY levels=";seed.levels(std::cout);std::cout<<" velocityColors="<<color.off.size()-1<<" A_nnz="<<A.v.n<<" S_nnz="<<S.v.n<<"\n";initSec=elapsed(t);refresh();}else{std::cout<<"H492_LEGACY_SKIPPED symbolic_S=1 schur_AMG=1 initial_momentum=1 host_coloring=1 S_nnz="<<S.v.n<<std::endl;}setup.A=Pattern{};setup.B=Pattern{};setup.G=Pattern{};setup.C=Pattern{};std::vector<Cell>().swap(setup.cells);Vec().swap(setup.a0);Vec().swap(setup.b);Vec().swap(setup.f);Vec().swap(setup.g);}
 void checked(){if(err.get()[0])throw std::runtime_error("invalid geometry, assembly scatter, diagonal or coarse factor");}
 void assemble(){auto t=Clock::now();err.zero();A.v.zero();RUN(fixed_k,A0.n,A0ids.p,A0.p,A.v.p);D.v.copy(B.v);C.v.zero();if(split34)f.copy(baseF);
#ifdef __CUDACC__
 assembly23_k<<<cells.n,128>>>(cells.n,cells.p,points.p,u.p,s.nu,A.view(),D.view(),C.view(),err.p,nut34,nq34,split34,directNut34);check(cudaGetLastError());
#else
 if(momentum_supg()){
   if(h473_cache())G.v.copy(G0);else{auto map=transpose_map(B.pat,G.pat);auto bv=B.v.get();Vec gv(map.size());for(size_t k=0;k<map.size();k++)gv[k]=bv[map[k]];G.v.put(gv);}
 }
 h470_volume(cells.n,cells.p,points.p,u.p,s.nu,A.view(),D.view(),C.view(),G.view(),err.p,nut34,nq34,split34,directNut34,momentum_supg()?1:0);
#endif
 if(nut34){RUN(inlet34_k,inletFaces.n*600,inletFaces.p,cells.p,points.p,nut34,nq34,s.inletVelocity,h481_inlet,A.view(),f.p,err.p);} if(wall_hook)wall_hook(); RUN(diag_k,A.pat.n,A.di.p,A.v.p,A.d.p,err.p);checked();
#ifndef __CUDACC__
 if(!h492_skip_legacy())
#endif
 multiply(S,B,B,&A.d,&C);sync();assemblySec+=elapsed(t);}
 void refresh(){if(!mg)throw std::logic_error("H492 legacy refresh requested in native-only mode");auto t=Clock::now();err.zero();mg->refresh(err);checked();refreshSec+=elapsed(t);refreshes++;}
 double residual(){ru.copy(f);mv(A,u,ru,-1,1);mv(G,p,ru,-1,1);rp.copy(g);mv(D,u,rp,-1,1);mv(C,p,rp,1,1);double a=norm(ru,sum)/bn0,b=norm(rp,sum)/bn1;return std::isfinite(a)&&std::isfinite(b)?std::max(a,b):std::numeric_limits<double>::infinity();}
 std::pair<int,double> solve(){if(!mg)throw std::logic_error("H492 legacy solve requested in native-only mode");auto t=Clock::now();int it=0;double rel=residual();for(;it<o.maxinner&&rel>o.inner;){ru.copy(f);mv(G,p,ru,-1,1);sweep(A,color,ru,u,false,o.damping);sweep(A,color,ru,u,true,o.damping);mg->rhs.copy(g);mv(D,u,mg->rhs,1,-1);mv(C,p,mg->rhs,-1,1);mg->cycle();mv(G,mg->x,tmp);RUN(corr23_k,u.n,u.p,tmp.p,A.d.p,o.alpha);RUN(axpy23_k,p.n,p.p,mg->x.p,o.alpha);rel=residual();++it;if(!std::isfinite(rel)||rel>1e9)break;}solveSec+=elapsed(t);return {it,rel};}
 void saveOld(){oldU.copy(u);oldP.copy(p);}void relax(){RUN(relax23_k,u.n,u.p,oldU.p,o.picard);RUN(relax23_k,p.n,p.p,oldP.p,o.picard);}
 Vec fields(){auto x=u.get(),y=p.get();x.insert(x.end(),y.begin(),y.end());return x;}
 void audit(const Vec&wind,const std::string&out){if(!mg)throw std::logic_error("H492 legacy audit requested in native-only mode");auto ref=s.assemble(wind);Blocks blocks(ref);auto compare=[&](const Mat&a,const Sparse&b){Vec val=a.v.get();double diff=0,den=0;for(int i=0;i<a.pat.n;i++){for(int k=a.pat.r[i];k<a.pat.r[i+1];k++){auto it=b[i].find(a.pat.c[k]);double v=it==b[i].end()?0:it->second;diff+=(val[k]-v)*(val[k]-v);den+=v*v;}for(auto[j,v]:b[i])if(a.pat.find(i,j)<0){diff+=v*v;den+=v*v;}}return sqrt(diff/std::max(den,1e-60));};auto sparseCSR=[](const CSR&a){return Pattern(a).sparse(a.val);};Vec rf=f.get(),rg=g.get();double rdiff=0,rden=0;for(int i=0;i<s.nv;i++){rdiff+=pow(rf[i]-ref.b[i],2);rden+=pow(ref.b[i],2);}for(int i=0;i<s.N;i++){rdiff+=pow(rg[i]-ref.b[s.nv+i],2);rden+=pow(ref.b[s.nv+i],2);}double rhs=sqrt(rdiff/std::max(rden,1e-60));double aa=compare(A,blocks.As),bb=compare(B,ref.B),gg=compare(G,sparseCSR(blocks.G)),dd=compare(D,sparseCSR(blocks.D)),cc=compare(C,sparseCSR(blocks.C)),ss=compare(S,blocks.Sa);std::cout<<"H23_ASSEMBLY_AUDIT A="<<aa<<" B="<<bb<<" G="<<gg<<" D="<<dd<<" C="<<cc<<" S="<<ss<<" rhs="<<rhs<<"\n";if(std::max({aa,bb,gg,dd,cc,ss,rhs})>1e-12)throw std::runtime_error("assembly parity failed");auto checkMG=[&](auto&&self,MG&level)->double{if(!level.child)return 0.;auto a=level.A.pat.sparse(level.A.v.get());auto r=level.R->pat.sparse(level.R->v.get()),p0=level.P->pat.sparse(level.P->v.get());auto ac=product(r,product(a,p0));return std::max(compare(*level.Ac,ac),self(self,*level.child));};double mgerr=checkMG(checkMG,*mg);std::cout<<"H23_RAP_AUDIT rel="<<mgerr<<"\n";if(mgerr>1e-12)throw std::runtime_error("RAP parity failed");(void)out;}
};
#ifndef H23_LIBRARY
int main(int argc,char**argv){try{std::cout<<std::setprecision(12);if(argc!=14)throw std::runtime_error("usage: mesh out zero|wind nu color sa|ua inner outer alpha picard maxinner damping audit0|1");Solver solver(read_mesh(argv[1]));std::string out=argv[2],mode=argv[3];solver.nu=std::stod(argv[4]);Options o;o.colored=true;o.smooth=std::string(argv[6])=="sa";o.inner=std::stod(argv[7]);o.outer=std::stod(argv[8]);o.alpha=std::stod(argv[9]);o.picard=std::stod(argv[10]);o.maxinner=std::stoi(argv[11]);o.damping=std::stod(argv[12]);if(std::string(argv[5])!="color"||(std::string(argv[6])!="sa"&&std::string(argv[6])!="ua")||!(solver.nu>0&&o.inner>0&&o.outer>0&&o.alpha>0&&o.alpha<=1&&o.picard>0&&o.picard<=1&&o.damping>0&&o.damping<=1&&o.maxinner>0))throw std::runtime_error("invalid options");bool audit=std::stoi(argv[13])!=0;std::filesystem::create_directories(out);Vec wind(solver.nv+solver.N);if(mode!="zero"){std::ifstream f(mode);for(double&v:wind)if(!(f>>v))throw std::runtime_error("invalid wind");}
#ifdef __CUDACC__
 size_t freeBefore=0,totalDevice=0,freeAfter=0;int dev=0;cudaDeviceProp prop{};check(cudaGetDevice(&dev));check(cudaGetDeviceProperties(&prop,dev));check(cudaMemGetInfo(&freeBefore,&totalDevice));std::cout<<"H23_DEVICE name="<<prop.name<<" sharedAssemblyBytes="<<sizeof(QuadData)*27+sizeof(int)<<" sharedLimitBytes="<<prop.sharedMemPerBlock<<" freeBeforeMiB="<<freeBefore/1048576.<<"\n";if(sizeof(QuadData)*27+sizeof(int)>prop.sharedMemPerBlock)throw std::runtime_error("insufficient shared memory per block");
#endif
 auto t=Clock::now();Persistent P(solver,o,wind);double setupSec=elapsed(t);
#ifdef __CUDACC__
 check(cudaMemGetInfo(&freeAfter,&totalDevice));std::cout<<"H23_DEVICE_MEMORY freeAfterMiB="<<freeAfter/1048576.<<" deltaMiB="<<(double(freeBefore)-double(freeAfter))/1048576.<<" trackedMiB="<<allocated/1048576.<<"\n";
#endif
if(audit){P.audit(wind,out);}
 size_t nalloc=allocations;std::cout<<"H23_SETUP nodes="<<solver.N<<" hex="<<solver.m.h.size()<<" nv="<<solver.nv<<" retainedMiB="<<allocated/1048576.<<" allocations="<<nalloc<<" seconds="<<setupSec<<"\n";int total=0,k=0;double rel=1;if(mode!="zero"){P.u.zero();P.p.zero();auto ans=P.solve();total=ans.first;rel=ans.second;}else for(;k<=o.maxouter;k++){rel=P.residual();std::cout<<"H23_PICARD it="<<k<<" rel="<<rel<<"\n";if(rel<=o.outer||k==o.maxouter||!std::isfinite(rel))break;P.saveOld();auto [it,r]=P.solve();total+=it;std::cout<<"H23_SIMPLE "<<(r<=o.inner?"PASS":"FAIL")<<" it="<<it<<" rel="<<r<<std::endl;if(!(r<=o.inner)){rel=std::numeric_limits<double>::infinity();break;}P.relax();P.assemble();P.refresh();}auto x=P.fields();savevec(out+"/solution.txt",x);if(audit&&mode=="zero"&&std::isfinite(rel)){P.audit(x,out);double ref=h2_residual(solver.assemble(x),x);std::cout<<"H23_TRUE_RESIDUAL cpu="<<ref<<"\n";if(fabs(ref-rel)>1e-10)throw std::runtime_error("final residual mismatch");}bool pass=rel<=(mode=="zero"?o.outer:o.inner);std::cout<<"H23_TIMING setup="<<setupSec<<" assemblyAndSchur="<<P.assemblySec<<" refresh="<<P.refreshSec<<" solve="<<P.solveSec<<" hierarchySeed="<<P.initSec<<" refreshes="<<P.refreshes<<" newAllocationsAfterSetup="<<allocations-nalloc<<" retainedMiB="<<allocated/1048576.<<"\n";std::cout<<"H23_"<<(mode=="zero"?"NONLINEAR":"FROZEN")<<" "<<(pass?"PASS":"FAIL")<<" it="<<k<<" totalSimple="<<total<<" rel="<<rel<<" seconds="<<elapsed(t)<<std::endl;return pass?0:2;}catch(const std::exception&e){std::cerr<<"H23_ERROR "<<e.what()<<'\n';return 1;}}
#endif
