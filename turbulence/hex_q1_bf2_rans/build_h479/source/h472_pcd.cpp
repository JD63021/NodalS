// H469a: hybrid H468 host assembly + native CUDA monolithic PCD.
// Compile as C++ for host-emulation, or as CUDA for native device execution.
#define H23_LIBRARY
#include "h23.cpp"
#include <fstream>
#include <limits>
#include <cstdio>

namespace h469 {
static std::map<std::string,CSR> matrices;
static std::map<std::string,Vec> vectors;
static const double* directF=nullptr;
static std::map<std::string,const double*> directMomentum;
static std::string key(const std::string&p){return p.substr(p.find_last_of("/")+1);}
const CSR& load(const std::string&p){return matrices.at(key(p));}
Vec readvec(const std::string&p,int n){auto v=vectors.at(key(p));if(int(v.size())!=n)throw std::runtime_error("H472 vector size");return v;}
void save(const std::string&p,const Vec&v){vectors[key(p)]=v;}
Sparse sparse(const CSR&a){return Pattern(a).sparse(a.val);}
std::unique_ptr<Mat> newmat(const CSR&a,bool diag=false){auto m=std::make_unique<Mat>(Pattern(a),false,diag);m->v.put(a.val);return m;}
void update(std::unique_ptr<Mat>&m,const CSR&a,bool diag=false){if(!m||m->pat.n!=a.n||m->pat.m!=a.m||m->pat.r!=a.row||m->pat.c!=a.col)m=newmat(a,diag);else m->v.put(a.val);}
KERNEL void assign_k(int n,double*y,const double*x,double alpha){IDX {y[i]=alpha*x[i];}}
KERNEL void jac_k(int n,double*x,const double*r,const double*d,double w){IDX {x[i]+=w*r[i]/d[i];}}
KERNEL void gather_k(int n,const int*ids,const double*x,double*y){IDX {y[i]=x[ids[i]];}}
KERNEL void scatter_k(int n,const int*ids,const double*x,double*y){IDX {y[ids[i]]=x[i];}}
KERNEL void boundary_k(int n,const double*r,const double*d,double*x){IDX {x[i]=r[i]*d[i];}}
KERNEL void divide_k(int n,const double*d,double*x){IDX {x[i]/=d[i];}}
KERNEL void weighted_dot_k(int n,const double*a,const double*b,int split,double w0,double w1,double*out){
#ifdef __CUDA_ARCH__
 __shared__ double sh[128];int i=blockIdx.x*blockDim.x+threadIdx.x,t=threadIdx.x;double w=i<split?w0:w1;sh[t]=i<n?(w*a[i])*(w*b[i]):0;__syncthreads();for(int k=64;k;k/=2){if(t<k)sh[t]+=sh[t+k];__syncthreads();}if(!t)atomicAdd(out,sh[0]);
#else
 for(int i=0;i<n;i++){double w=i<split?w0:w1;*out+=(w*a[i])*(w*b[i]);}
#endif
}
double dotw(int n,const double*a,const double*b,Buf<double>&sum,int split=0,double w0=1,double w1=1){sum.zero();RUN(weighted_dot_k,n,a,b,split,w0,w1,sum.p);return sum.get()[0];}
double l2(int n,const double*a,Buf<double>&sum){return sqrt(dotw(n,a,a,sum));}
void matvec(const Mat&a,const double*x,double*y,double alpha=1,double beta=0){RUN(mv_k,a.pat.n,a.view(),x,y,alpha,beta);}
KERNEL void blockgs_k(int n,const int*ids,int np,View a,const double*inv,const double*b,double*x,double damp){IDX {int j=ids[i];double rr[3]={},dx[3]={};for(int d=0;d<3;d++){int row=j+d*np;rr[d]=b[row];for(int k=a.r[row];k<a.r[row+1];k++)rr[d]-=a.v[k]*x[a.c[k]];}for(int d=0;d<3;d++)for(int e=0;e<3;e++)dx[d]+=inv[9*j+3*d+e]*rr[e];for(int d=0;d<3;d++)x[j+d*np]+=damp*dx[d];}}
void block_inverse(const CSR&a,int np,const std::vector<int>&ids,Vec&out){for(int j=0;j<np;j++){double q[3][6]={};for(int d=0;d<3;d++){q[d][3+d]=1;for(int e=0;e<3;e++){int k=ids[9*j+3*d+e];q[d][e]=k<0?0:a.val[k];}}for(int d=0;d<3;d++){int p=d;for(int e=d+1;e<3;e++)if(fabs(q[e][d])>fabs(q[p][d]))p=e;if(!(fabs(q[p][d])>0))throw std::runtime_error("singular momentum node block");for(int k=0;k<6;k++)std::swap(q[p][k],q[d][k]);double v=q[d][d];for(int k=0;k<6;k++)q[d][k]/=v;for(int e=0;e<3;e++)if(e!=d){v=q[e][d];for(int k=0;k<6;k++)q[e][k]-=v*q[d][k];}}for(int d=0;d<3;d++)for(int e=0;e<3;e++){double v=q[d][3+e];if(!std::isfinite(v))throw std::runtime_error("nonfinite block inverse");out[9*j+3*d+e]=v;}}}
KERNEL void block_inverse475_k(int n,View a,const int*ids,double*out,int*err){IDX {int j=i,np=n;double q[3][6]={};for(int d=0;d<3;d++){q[d][3+d]=1;for(int e=0;e<3;e++){int k=ids[9*j+3*d+e];q[d][e]=k<0?0:a.v[k];}}for(int d=0;d<3;d++){int p=d;for(int e=d+1;e<3;e++)if(fabs(q[e][d])>fabs(q[p][d]))p=e;if(!(fabs(q[p][d])>0)){fail(err);return;}for(int k=0;k<6;k++){double tmp=q[p][k];q[p][k]=q[d][k];q[d][k]=tmp;}double v=q[d][d];for(int k=0;k<6;k++)q[d][k]/=v;for(int e=0;e<3;e++)if(e!=d){v=q[e][d];for(int k=0;k<6;k++)q[e][k]-=v*q[d][k];}}for(int d=0;d<3;d++)for(int e=0;e<3;e++){double v=q[d][3+e];if(!finite23(v)){fail(err);return;}out[9*j+3*d+e]=v;}}}
KERNEL void color475_k(int n,View a,int np,const int*colors,int*err){IDX {for(int k=a.r[i];k<a.r[i+1];k++){int j=a.c[k];if(a.v[k]!=0&&i%np!=j%np&&colors[i%np]==colors[j%np])fail(err);}}}
KERNEL void f475_k(int n,const int*src,const double*f,const double*robin,double*out,int*err){IDX {double x=(src[i]<0?0.:f[src[i]])+robin[i];if(!finite23(x))fail(err);out[i]=x;}}
// Use the inherited NodalS native SA hierarchy and Galerkin refresh. Auxiliary
// Mp/Kp use one weighted Jacobi pre/post; S0 uses symmetric colored GS.
#include "h479_float.hpp"
struct Vcycle {
 std::unique_ptr<H479MG> fp; bool useFloat=false; long long floatCycles=0;
 std::unique_ptr<MG> mg; std::vector<double> omegas; bool jac;
 Buf<double> rr, pp, ap, zz, sum; int n, cycles=0, pcgits=0, misses=0; double maxrel=0;
 Vcycle(Mat&a,const Sparse&host,bool j):jac(j),rr(a.pat.n),pp(a.pat.n),ap(a.pat.n),zz(a.pat.n),sum(1),n(a.pat.n){
  AMG seed(host,true,false);mg=std::make_unique<MG>(a,seed);for(auto*s=&seed;s;s=s->child.get()){double bound=0;for(int i=0;i<s->A.n;i++){double t=0;for(int k=s->A.row[i];k<s->A.row[i+1];k++)t+=fabs(s->A.val[k]/s->A.diag[i]);bound=std::max(bound,t);}omegas.push_back((4./3)/bound);}Buf<int>err(1);err.zero();mg->refresh(err);if(err.get()[0])throw std::runtime_error("native AMG diagonal/coarse factor failed");
 }
 void jac_cycle(MG&m,int l){if(!m.child){RUN(coarse23_k,1,m.A.pat.n,m.L.p,m.rhs.p,m.x.p);return;}m.x.zero();RUN(jac_k,m.A.pat.n,m.x.p,m.rhs.p,m.A.d.p,omegas[l]);m.r.copy(m.rhs);mv(m.A,m.x,m.r,-1,1);mv(*m.R,m.r,m.child->rhs);jac_cycle(*m.child,l+1);mv(*m.P,m.child->x,m.x,1,1);m.r.copy(m.rhs);mv(m.A,m.x,m.r,-1,1);RUN(jac_k,m.A.pat.n,m.x.p,m.r.p,m.A.d.p,omegas[l]);}
 void fpRefresh(int*err,bool refresh){bool fresh=!fp;if(fresh)fp=std::make_unique<H479MG>(*mg);if(fresh||refresh)fp->refresh(err,fresh);}
 void one(const double*b,double*x){if(useFloat){fp->one(b,x,jac,omegas);cycles++;floatCycles++;return;}RUN(assign_k,n,mg->rhs.p,b,1.);if(jac)jac_cycle(*mg,0);else mg->cycle();RUN(assign_k,n,x,mg->x.p,1.);cycles++;}
 void solve(const double*b,double*x,int fixed,double tol=0,int cap=100){
  RUN(assign_k,n,x,b,0.);if(tol==0){for(int i=0;i<fixed;i++){RUN(assign_k,n,rr.p,b,1.);matvec(mg->A,x,rr.p,-1,1);one(rr.p,zz.p);RUN(axpy23_k,n,x,zz.p,1.);}return;}
  RUN(assign_k,n,rr.p,b,1.);double bnorm=l2(n,b,sum);if(bnorm==0)return;double rel=1,rho0=0;int it=0;
  while(it<cap&&rel>tol){one(rr.p,zz.p);double rho=dotw(n,rr.p,zz.p,sum);if(!(rho>0&&std::isfinite(rho)))throw std::runtime_error("S0 PCG preconditioner not positive");if(it==0)pp.copy(zz);else{double beta=rho/rho0;RUN(assign_k,n,pp.p,pp.p,beta);RUN(axpy23_k,n,pp.p,zz.p,1.);}matvec(mg->A,pp.p,ap.p);double den=dotw(n,pp.p,ap.p,sum);if(!(den>0&&std::isfinite(den)))throw std::runtime_error("S0 PCG operator not positive");double alpha=rho/den;RUN(axpy23_k,n,x,pp.p,alpha);RUN(axpy23_k,n,rr.p,ap.p,-alpha);rho0=rho;it++;rel=l2(n,rr.p,sum)/bnorm;}
  RUN(assign_k,n,rr.p,b,1.);matvec(mg->A,x,rr.p,-1,1);rel=l2(n,rr.p,sum)/bnorm;if(!std::isfinite(rel))throw std::runtime_error("nonfinite S0 PCG");pcgits+=it;misses+=rel>tol*(1+1e-10);maxrel=std::max(maxrel,rel);
 }
};
#ifdef __CUDACC__
__global__ void h478_dots(int n,const double*t,const double*const*V,int split,double w0,double w1,double*out){
 __shared__ double sh[128];int b=blockIdx.y,i=blockIdx.x*128+threadIdx.x,k=threadIdx.x;double w=i<split?w0:w1;sh[k]=i<n?(w*t[i])*(w*V[b][i]):0.;__syncthreads();for(int step=64;step;step/=2){if(k<step)sh[k]+=sh[k+step];__syncthreads();}if(!k)atomicAdd(out+b,sh[0]);}
#endif
KERNEL void h478_sub(int n,double*t,const double*const*V,const double*h,int m){IDX {double a=t[i];for(int j=0;j<m;j++)a-=h[j]*V[j][i];t[i]=a;}}
struct Session {
 static constexpr int RESTART=30;
 std::string path;int np,nv,n;CSR mhost,rhost,khost,bhost;std::vector<int> interior,ii;Vec mask,kbd;
 std::unique_ptr<Mat>A,Ap,G,D,C,F,B,Bt,M,Ki,S0;std::unique_ptr<Coloring>col;std::unique_ptr<Buf<int>> intids;std::unique_ptr<Buf<double>> kboundary,kiR,kiX;
 std::unique_ptr<Vcycle>mgM,mgK,mgS;
 Buf<double> blockInv,b,x,r,t,sum,pr,pm,pf,pc,cor,cr;
 Buf<int> refreshErr{1};std::vector<int> blockIds,colors,Fmap,Rmap;Vec blockHost,Fvalues;std::unique_ptr<Buf<int>> blockDevice,colorDevice,Finverse;std::unique_ptr<Buf<double>> Frobin;int schurBuilds=0,schurRefreshes=0,Fbuilds=0,blockMapBuilds=0;size_t lastAlloc=0;bool rebuildNext=false;
 int rebuildInterval=0;bool rebuildOnMiss=false;
 std::vector<std::unique_ptr<Buf<double>>> Vv,Z;
 std::unique_ptr<Buf<const double*>> batchV;std::unique_ptr<Buf<double>> batchH,acceptedOld;bool acceptedReady=false;long long dotBatches=0,dotScalars=0,oldDotCalls=0;
 std::unique_ptr<H479Momentum> fpMomentum;std::unique_ptr<Buf<double>> fpInitial;bool wantMom=std::getenv("H479_MOMENTUM"),wantMG=std::getenv("H479_AMG"),useMom=false,disabled=false;int floatFallbacks=0;long long floatPairs=0;double fpRefreshSeconds=0;
 int pairs=2,workpairs=0,auxcycles=1,schurcap=100,mode=0;double damp=.2,stol=0,w0=1,w1=1;bool preonly=false;int updates=0;
 explicit Session(const std::string&p):path(p),np(load(p+"/M.csr").n),nv(3*np),n(4*np),mhost(load(p+"/M.csr")),rhost(load(p+"/R.csr")),khost(load(p+"/K.csr")),bhost(load(p+"/B.csr")),ii(np,-1),mask(readvec(p+"/outlet.txt",np)),kbd(np),blockInv(9*np),b(n),x(n),r(n),t(n),sum(1),pr(np),pm(np),pf(np),pc(np),cor(n),cr(n){
  const char*ri=std::getenv("H474_SCHUR_REBUILD_INTERVAL");rebuildInterval=ri?std::stoi(ri):0;const char*rm=std::getenv("H474_SCHUR_REBUILD_ON_MISS");rebuildOnMiss=rm&&std::string(rm)=="1";
  if(bhost.m!=nv||bhost.n!=np)throw std::runtime_error("H469 requires component-major 3*N velocity DOFs");
  M=newmat(mhost,true);mgM=std::make_unique<Vcycle>(*M,sparse(mhost),true);col=std::make_unique<Coloring>(M->pat);auto ids=col->ids->get();colors.resize(np);for(size_t k=0;k+1<col->off.size();k++)for(int j=col->off[k];j<col->off[k+1];j++)colors[ids[j]]=k;
  B=newmat(bhost);auto bt=trans(B->pat);auto map=transpose_map(B->pat,bt);Vec bv(map.size());for(size_t k=0;k<map.size();k++)bv[k]=bhost.val[map[k]];Bt=std::make_unique<Mat>(std::move(bt));Bt->v.put(bv);
  for(int i=0;i<np;i++){if(mask[i]==0){ii[i]=interior.size();interior.push_back(i);}else{if(mask[i]!=1||!(khost.diag[i]>0))throw std::runtime_error("bad auxiliary outlet mask/diagonal");kbd[i]=1/khost.diag[i];}}
  if(interior.empty()||interior.size()==size_t(np))throw std::runtime_error("Kp needs outlet and interior pressure nodes");
  Sparse ki(interior.size());for(int i:interior)for(int k=khost.row[i];k<khost.row[i+1];k++){int j=khost.col[k];if(ii[j]>=0&&khost.val[k]!=0)ki[ii[i]][ii[j]]=khost.val[k];}
  Ki=newmat(CSR(ki,ki.size()),true);mgK=std::make_unique<Vcycle>(*Ki,ki,true);intids=std::make_unique<Buf<int>>(interior);kboundary=std::make_unique<Buf<double>>(kbd);kiR=std::make_unique<Buf<double>>(interior.size());kiX=std::make_unique<Buf<double>>(interior.size());
  for(int j=0;j<=RESTART;j++){Vv.emplace_back(new Buf<double>(n));if(j<RESTART)Z.emplace_back(new Buf<double>(n));}
  if(std::getenv("H478_BATCHED")){std::vector<const double*> ptr;for(int j=0;j<RESTART;j++)ptr.push_back(Vv[j]->p);batchV=std::make_unique<Buf<const double*>>(ptr);batchH=std::make_unique<Buf<double>>(RESTART);}
  if(std::getenv("H477_FIELDS"))acceptedOld=std::make_unique<Buf<double>>(n);
 }
 Mat& momentum(){return preonly?*Ap:*A;}
 void refresh(){
  auto start=Clock::now();size_t alloc0=allocations;
  const auto&a=load(path+"/A.csr");const auto&g=load(path+"/G.csr");const auto&d=load(path+"/D.csr");const auto&c=load(path+"/C.csr");const auto&f=load(path+"/F.csr");
  auto checkshape=[](const CSR&m,int n,int p){if(m.n!=n||m.m!=p)throw std::runtime_error("block shape mismatch");};checkshape(a,nv,nv);checkshape(g,nv,np);checkshape(d,np,nv);checkshape(c,np,np);checkshape(f,np,np);
  auto fixed=[&](std::unique_ptr<Mat>&m,const CSR&h,bool diag=false){if(m&&(m->pat.n!=h.n||m->pat.m!=h.m||m->pat.r!=h.row||m->pat.c!=h.col))throw std::runtime_error("H474 matrix graph changed");update(m,h,diag);};
  auto handoff=[&](const char*name,std::unique_ptr<Mat>&m,const CSR&h,bool diag=false){auto i=directMomentum.find(name);if(i==directMomentum.end()){fixed(m,h,diag);return;}if(!m)m=std::make_unique<Mat>(Pattern(h),false,diag);else if(m->pat.n!=h.n||m->pat.m!=h.m||m->pat.r!=h.row||m->pat.c!=h.col)throw std::runtime_error("H476 graph changed");RUN(assign_k,m->v.n,m->v.p,i->second,1.);};
  if(!directMomentum.empty()&&(preonly||!std::getenv("H475_DEVICE_BLOCKS")))throw std::runtime_error("H476 direct momentum requires physical operator and device block inverse");
  handoff("A.csr",A,a,true);handoff("G.csr",G,g);handoff("D.csr",D,d);handoff("C.csr",C,c);const auto&pa=preonly?load(path+"/Apre.csr"):a;checkshape(pa,nv,nv);if(preonly)fixed(Ap,pa,true);
  auto&am=momentum();if(blockIds.empty()){blockIds.resize(size_t(np)*9);blockHost.resize(size_t(np)*9);for(int j=0;j<np;j++)for(int d=0;d<3;d++)for(int e=0;e<3;e++)blockIds[9*j+3*d+e]=am.pat.find(j+d*np,j+e*np);blockMapBuilds++;if(std::getenv("H475_DEVICE_BLOCKS")){blockDevice=std::make_unique<Buf<int>>(blockIds);colorDevice=std::make_unique<Buf<int>>(colors);}}
  refreshErr.zero();if(blockDevice){RUN(block_inverse475_k,np,am.view(),blockDevice->p,blockInv.p,refreshErr.p);RUN(color475_k,nv,am.view(),np,colorDevice->p,refreshErr.p);}else{block_inverse(pa,np,blockIds,blockHost);blockInv.put(blockHost);for(int i=0;i<nv;i++)for(int k=pa.row[i];k<pa.row[i+1];k++){int j=pa.col[k];if(pa.val[k]!=0&&i%np!=j%np&&colors[i%np]==colors[j%np])throw std::runtime_error("invalid node-block coloring");}}
  RUN(diag_k,nv,am.di.p,am.v.p,am.d.p,refreshErr.p);if(refreshErr.get()[0])throw std::runtime_error("bad momentum diagonal/block/color");
  size_t saved=0;for(auto&kv:directMomentum)saved+=matrices.at(kv.first).col.size()*sizeof(double);std::cout<<"H476_HANDOFF update="<<updates+1<<" direct_blocks="<<directMomentum.size()<<" H2D_bytes_avoided="<<saved<<std::endl;
  // Fixed union graph for F+R, including structural zeros and auxiliary outlet restriction.
  if(!F){std::vector<std::vector<int>> adj(np);for(int i=0;i<np;i++){auto add=[&](int j){if(i==j||(!mask[i]&&!mask[j]))adj[i].push_back(j);};for(int k=f.row[i];k<f.row[i+1];k++)add(f.col[k]);for(int k=rhost.row[i];k<rhost.row[i+1];k++)add(rhost.col[k]);std::sort(adj[i].begin(),adj[i].end());adj[i].erase(std::unique(adj[i].begin(),adj[i].end()),adj[i].end());}F=std::make_unique<Mat>(Pattern(adj,np));Fmap.assign(f.col.size(),-1);Rmap.assign(rhost.val.size(),-1);for(int i=0;i<np;i++){for(int k=f.row[i];k<f.row[i+1];k++)Fmap[k]=F->pat.find(i,f.col[k]);for(int k=rhost.row[i];k<rhost.row[i+1];k++)Rmap[k]=F->pat.find(i,rhost.col[k]);}Fvalues.resize(F->v.n);if(directF){std::vector<int> inverse(F->v.n,-1);Vec robin(F->v.n,0.);for(size_t k=0;k<Fmap.size();k++)if(Fmap[k]>=0)inverse[Fmap[k]]=k;for(size_t k=0;k<Rmap.size();k++)if(Rmap[k]>=0)robin[Rmap[k]]+=rhost.val[k];Finverse=std::make_unique<Buf<int>>(inverse);Frobin=std::make_unique<Buf<double>>(robin);}Fbuilds++;}
  if(Fmap.size()!=f.col.size())throw std::runtime_error("H475 F graph size changed");if(directF){if(!Finverse||!Frobin)throw std::runtime_error("H475 F mode changed");refreshErr.zero();RUN(f475_k,F->v.n,Finverse->p,directF,Frobin->p,F->v.p,refreshErr.p);if(refreshErr.get()[0])throw std::runtime_error("H475 nonfinite F");}else{std::fill(Fvalues.begin(),Fvalues.end(),0.);for(size_t k=0;k<Fmap.size();k++)if(Fmap[k]>=0)Fvalues[Fmap[k]]=f.val[k];for(size_t k=0;k<Rmap.size();k++)if(Rmap[k]>=0)Fvalues[Rmap[k]]+=rhost.val[k];F->v.put(Fvalues);}
  std::cout<<"H475_HANDOFF update="<<updates+1<<" direct_F="<<(directF!=nullptr)<<" F_bytes_avoided="<<(directF?(f.col.size()+F->v.n)*sizeof(double):0)<<" device_blocks="<<bool(blockDevice)<<std::endl;
  if(!S0)S0=std::make_unique<Mat>(symbolic(B->pat,Bt->pat,&C->pat),true,true);multiply(*S0,*B,*B,&am.d,C.get());sync();double matrixSeconds=elapsed(start);auto st=Clock::now();bool rebuilt=!mgS||rebuildNext||(rebuildInterval>0&&updates%rebuildInterval==0);rebuildNext=false;
  auto build=[&](){mgS.reset();auto sv=S0->v.get();mgS=std::make_unique<Vcycle>(*S0,S0->pat.sparse(sv),false);schurBuilds++;};
  if(rebuilt)build();else{refreshErr.zero();mgS->mg->refresh(refreshErr);if(refreshErr.get()[0]){build();rebuilt=true;}}
  schurRefreshes++;mgS->cycles=mgS->pcgits=mgS->misses=0;mgS->maxrel=0;sync();double schurSeconds=elapsed(st);
  auto ft=Clock::now();size_t fa=allocated;refreshErr.zero();useMom=wantMom&&!disabled;mgM->useFloat=mgK->useFloat=mgS->useFloat=wantMG&&!disabled;
  if(useMom||mgM->useFloat){if(!fpInitial)fpInitial=std::make_unique<Buf<double>>(n);if(useMom){if(!fpMomentum)fpMomentum=std::make_unique<H479Momentum>(am,np);fpMomentum->refresh(blockInv,refreshErr.p);}if(mgM->useFloat){mgM->fpRefresh(refreshErr.p,false);mgK->fpRefresh(refreshErr.p,false);mgS->fpRefresh(refreshErr.p,true);}if(refreshErr.get()[0]){disableFloat();std::cout<<"H479_FALLBACK reason=matrix_cast update="<<updates+1<<std::endl;}}
  sync();fpRefreshSeconds=elapsed(ft);std::cout<<"H479_REFRESH update="<<updates+1<<" momentum_fp32="<<useMom<<" amg_fp32="<<mgM->useFloat<<" seconds="<<fpRefreshSeconds<<" additional_allocated_bytes="<<(allocated-fa)<<std::endl;
  std::cout<<"H474_PCD update="<<updates+1<<" hierarchy_builds="<<schurBuilds<<" numeric_refreshes="<<schurRefreshes<<" rebuilt="<<rebuilt<<" F_pattern_builds="<<Fbuilds<<" block_map_builds="<<blockMapBuilds<<" refresh_allocations="<<allocations-alloc0<<" alloc_since_previous="<<(updates?allocations-lastAlloc:0)<<" matrix_seconds="<<matrixSeconds<<" schur_seconds="<<schurSeconds<<std::endl;lastAlloc=allocations;
  mgM->cycles=mgK->cycles=0;workpairs=0;
  Vec rhs=readvec(path+"/f.txt",nv),rhsP=readvec(path+"/g.txt",np);rhs.insert(rhs.end(),rhsP.begin(),rhsP.end());b.put(rhs);bool reused=acceptedOld&&acceptedReady;if(!reused)x.put(readvec(path+"/x0.txt",n));if(acceptedOld){acceptedOld->copy(x);acceptedReady=false;}std::cout<<"H477_FLOW_START update="<<updates+1<<" reused="<<reused<<" H2D_bytes_avoided="<<(reused?size_t(n)*sizeof(double):0)<<std::endl;auto scale=readvec(path+"/scales.txt",2);if(!(scale[0]>0&&scale[1]>0))throw std::runtime_error("invalid block scales");w0=1/scale[0];w1=1/scale[1];updates++;
 }
 void H(const double*v,double*y){matvec(*A,v,y);matvec(*G,v+nv,y,1,1);matvec(*D,v,y+nv);matvec(*C,v+nv,y+nv,-1,1);}
 void residual(const double*v,double*y){H(v,y);RUN(assign_k,n,y,y,-1.);RUN(axpy23_k,n,y,b.p,1.);}
 double dot(const double*a,const double*b_){return dotw(n,a,b_,sum,nv,w0,w1);}
 double normw(const double*a){return sqrt(dot(a,a));}
 void disableFloat(){useMom=false;mgM->useFloat=mgK->useFloat=mgS->useFloat=false;disabled=true;floatFallbacks++;}
 void av(const double*rhs,double*u){if(useMom){auto&f=*fpMomentum;RUN(h479_cast,nv,rhs,f.rhs.p,nullptr,false);f.x.zero();int nc=col->off.size()-1;for(int pair=0;pair<pairs;pair++){for(int pass=0;pass<2;pass++)for(int k=0;k<nc;k++){int j=pass?nc-1-k:k;RUN(h479_block,col->off[j+1]-col->off[j],col->ids->p+col->off[j],np,f.A.view(),f.inv.p,f.rhs.p,f.x.p,float(damp));}workpairs++;floatPairs++;}RUN(h479_widen,nv,f.x.p,u);return;}RUN(assign_k,nv,u,rhs,0.);auto&am=momentum();int nc=col->off.size()-1;for(int pair=0;pair<pairs;pair++){for(int pass=0;pass<2;pass++)for(int k=0;k<nc;k++){int j=pass?nc-1-k:k;RUN(blockgs_k,col->off[j+1]-col->off[j],col->ids->p+col->off[j],np,am.view(),blockInv.p,rhs,u,damp);}workpairs++;}}
 void pcd(const double*rhs,double*p){mgM->solve(rhs,pm.p,auxcycles);matvec(*F,pm.p,pf.p);RUN(gather_k,intids->n,intids->p,pf.p,kiR->p);mgK->solve(kiR->p,kiX->p,auxcycles);RUN(boundary_k,np,pf.p,kboundary->p,p);RUN(scatter_k,intids->n,intids->p,kiX->p,p);}
 void schur(const double*rhs,double*z){RUN(assign_k,np,pr.p,rhs+nv,-1.);mgS->solve(pr.p,z+nv,1,stol,schurcap);matvec(*Bt,z+nv,z,-1);RUN(divide_k,nv,momentum().d.p,z);}
 void pre(const double*rhs,double*z){av(rhs,z);RUN(assign_k,np,pr.p,rhs+nv,-1.);matvec(*D,z,pr.p,1,1);pcd(pr.p,z+nv);if(mode==0){H(z,cr.p);RUN(assign_k,n,cr.p,cr.p,-1.);RUN(axpy23_k,n,cr.p,rhs,1.);schur(cr.p,cor.p);RUN(axpy23_k,n,z,cor.p,1.);}}
 void orthogonalize(int j,double h[RESTART+1][RESTART]){for(int pass=0;pass<2;pass++){if(!batchV){for(int i=0;i<=j;i++){double a=dot(t.p,Vv[i]->p);h[i][j]+=a;RUN(axpy23_k,n,t.p,Vv[i]->p,-a);oldDotCalls++;}}else{batchH->zero();
#ifdef __CUDACC__
 h478_dots<<<dim3((n+127)/128,j+1),128>>>(n,t.p,batchV->p,nv,w0,w1,batchH->p);check(cudaGetLastError());
#else
 for(int k=0;k<=j;k++)for(int i=0;i<n;i++){double w=i<nv?w0:w1;batchH->p[k]+=(w*t.p[i])*(w*Vv[k]->p[i]);}
#endif
 auto a=batchH->get();for(int k=0;k<=j;k++)h[k][j]+=a[k];RUN(h478_sub,n,t.p,batchV->p,batchH->p,j+1);dotBatches++;dotScalars+=j+1;}}}
 void solveCore(double tol,int cap,double*report){dotBatches=dotScalars=oldDotCalls=0;
  residual(x.p,r.p);double r0=normw(r.p);if(!std::isfinite(r0))throw std::runtime_error("FGMRES nonfinite initial residual");double rn=r0,goal=std::max(1e-13,tol*r0);int its=0;
  while(rn>goal&&its<cap){RUN(assign_k,n,Vv[0]->p,r.p,1/rn);double h[RESTART+1][RESTART]={},cs[RESTART]={},sn[RESTART]={},gg[RESTART+1]={};gg[0]=rn;int m=0;
   for(int j=0;j<RESTART&&its<cap;j++){pre(Vv[j]->p,Z[j]->p);H(Z[j]->p,t.p);orthogonalize(j,h);double sub=h[j+1][j]=normw(t.p);if(sub>1e-25)RUN(assign_k,n,Vv[j+1]->p,t.p,1/sub);for(int i=0;i<j;i++){double a=h[i][j],d=h[i+1][j];h[i][j]=cs[i]*a+sn[i]*d;h[i+1][j]=-sn[i]*a+cs[i]*d;}double q=hypot(h[j][j],h[j+1][j]);if(!(q>0&&std::isfinite(q)))throw std::runtime_error("FGMRES breakdown");cs[j]=h[j][j]/q;sn[j]=h[j+1][j]/q;h[j][j]=q;h[j+1][j]=0;gg[j+1]=-sn[j]*gg[j];gg[j]*=cs[j];its++;m=j+1;if(fabs(gg[j+1])<=goal||sub<=1e-25)break;}
   double y[RESTART]={};for(int i=m-1;i>=0;i--){y[i]=gg[i];for(int j=i+1;j<m;j++)y[i]-=h[i][j]*y[j];y[i]/=h[i][i];}for(int j=0;j<m;j++)RUN(axpy23_k,n,x.p,Z[j]->p,y[j]);residual(x.p,r.p);rn=normw(r.p);if(!std::isfinite(rn))throw std::runtime_error("FGMRES nonfinite residual");
  }
  save(path+"/h469_before.txt",x.get());double drop=rn/std::max(r0,1e-300);schur(r.p,cor.p);H(cor.p,t.p);double den=dotw(np,t.p+nv,t.p+nv,sum),num=dotw(np,r.p+nv,t.p+nv,sum);double alpha=std::max(0.,std::min(1.,num/std::max(den,1e-300)));RUN(axpy23_k,n,x.p,cor.p,alpha);residual(x.p,r.p);double fin=normw(r.p);if(!std::isfinite(fin))throw std::runtime_error("FGMRES nonfinite final residual");auto host=x.get();for(double a:host)if(!std::isfinite(a))throw std::runtime_error("nonfinite answer");save(path+"/answer.txt",host);
  std::cout<<"H478_REDUCTIONS update="<<updates<<" batched="<<bool(batchV)<<" orthogonalization_batches="<<dotBatches<<" orthogonalization_dots="<<(dotScalars+oldDotCalls)<<" orthogonalization_host_syncs="<<(dotBatches+oldDotCalls)<<std::endl;
  if(rebuildOnMiss&&(drop>tol*(1+1e-10)||mgS->misses>0))rebuildNext=true;
  report[0]=its;report[1]=drop;report[2]=alpha;report[3]=workpairs;report[4]=mgM->cycles+mgK->cycles;report[5]=mgS->cycles;report[6]=mgS->pcgits;report[7]=mgS->misses;report[8]=mgS->maxrel;report[9]=col->off.size()-1;report[10]=r0;report[11]=fin;report[12]=allocated/1048576.;report[13]=updates;report[14]=allocations;
 }
 void solve(double tol,int cap,double*report){
  floatPairs=0;mgM->floatCycles=mgK->floatCycles=mgS->floatCycles=0;bool active=useMom||mgM->useFloat;if(active)fpInitial->copy(x);
  try{solveCore(tol,cap,report);}catch(const std::runtime_error&e){std::string msg=e.what();if(!active||(msg.find("FGMRES")==std::string::npos&&msg.find("S0 PCG")==std::string::npos&&msg!="nonfinite answer"))throw;disableFloat();std::cout<<"H479_FALLBACK reason=numerical_breakdown update="<<updates<<" detail="<<msg<<std::endl;x.copy(*fpInitial);workpairs=0;mgM->cycles=mgK->cycles=mgS->cycles=mgS->pcgits=mgS->misses=0;mgS->maxrel=0;solveCore(tol,cap,report);}
  std::cout<<"H479_PRECISION update="<<updates<<" momentum_fp32="<<useMom<<" amg_fp32="<<mgM->useFloat<<" fp32_momentum_pairs="<<floatPairs<<" fp32_aux_cycles="<<mgM->floatCycles+mgK->floatCycles<<" fp32_schur_cycles="<<mgS->floatCycles<<" fallbacks="<<floatFallbacks<<std::endl;
 }
};
static std::unique_ptr<Session> session;
}
extern "C" int h469_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
extern "C" int h469_run(const char*path,double tol,int cap,int pairs,double damp,int cycles,double stol,int schurcap,int mode,int preonly,double*report,char*error,int errorlen){try{
#ifdef __CUDACC__
 int dev=0;check(cudaGetDevice(&dev));
#endif
 if(!(tol>0&&tol<1&&cap>0&&pairs>0&&damp>0&&damp<2&&cycles>0&&stol>=0&&stol<1&&schurcap>0&&(mode==0||mode==1)))throw std::runtime_error("invalid H469 linear controls");
 using namespace h469;if(!session||session->path!=path){session.reset();session=std::make_unique<Session>(path);}auto&s=*session;s.pairs=pairs;s.damp=damp;s.auxcycles=cycles;s.stol=stol;s.schurcap=schurcap;s.mode=mode;s.preonly=preonly!=0;auto t=Clock::now();s.refresh();report[15]=elapsed(t);t=Clock::now();s.solve(tol,cap,report);sync();report[16]=elapsed(t);return 0;
 }catch(const std::exception&e){std::snprintf(error,errorlen,"%s",e.what());h469::session.reset();return 1;}}
extern "C" void h469_reset(){h469::session.reset();}

extern "C" int h472_matrix(const char*name,int n,int m,int nz,const int*r,const int*c,const double*v){try{auto&a=h469::matrices[name];if(n<1||m<1||nz<0||r[0]!=0||r[n]!=nz)throw std::runtime_error("CSR shape");if(a.row.empty()){a.n=n;a.m=m;a.row.assign(r,r+n+1);a.col.assign(c,c+nz);a.val.resize(nz);a.diag.resize(n);for(int i=0;i<n;i++){if(r[i]>r[i+1]||r[i]<0||r[i+1]>nz)throw std::runtime_error("row");int prev=-1;for(int j=r[i];j<r[i+1];j++){if(c[j]<=prev||c[j]>=m)throw std::runtime_error("entry");prev=c[j];}}}else if(a.n!=n||a.m!=m||a.col.size()!=size_t(nz)||!std::equal(a.row.begin(),a.row.end(),r)||!std::equal(a.col.begin(),a.col.end(),c))throw std::runtime_error("H474 changed CSR graph");std::copy(v,v+nz,a.val.begin());std::fill(a.diag.begin(),a.diag.end(),0.);for(int i=0;i<n;i++)for(int j=r[i];j<r[i+1];j++){if(!std::isfinite(v[j]))throw std::runtime_error("nonfinite entry");if(c[j]==i)a.diag[i]=v[j];}return 0;}catch(...){return 1;}}
extern "C" int h472_vector(const char*name,int n,const double*v){try{h469::vectors[name].assign(v,v+n);for(double x:h469::vectors[name])if(!std::isfinite(x))return 1;return 0;}catch(...){return 1;}}
extern "C" int h472_get(const char*name,int n,double*v){try{const auto&a=h469::vectors.at(name);if(int(a.size())!=n)return 1;std::copy(a.begin(),a.end(),v);return 0;}catch(...){return 1;}}

extern "C" int h475_bind_f(int n,int nz,const int*r,const int*c,const double*v){try{if(n<1||nz<0||!v||r[0]!=0||r[n]!=nz)return 1;auto&a=h469::matrices["F.csr"];if(a.row.empty()){a.n=a.m=n;a.row.assign(r,r+n+1);a.col.assign(c,c+nz);for(int i=0;i<n;i++){if(r[i]>r[i+1]||r[i]<0||r[i+1]>nz)return 1;int last=-1;for(int k=r[i];k<r[i+1];k++){if(c[k]<=last||c[k]>=n)return 1;last=c[k];}}}else if(a.n!=n||a.col.size()!=size_t(nz)||!std::equal(a.row.begin(),a.row.end(),r)||!std::equal(a.col.begin(),a.col.end(),c))return 1;h469::directF=v;return 0;}catch(...){return 1;}}

extern "C" int h476_bind_matrix(const char*name,int n,int m,int nz,const int*r,const int*c,const double*v){try{std::string key(name);if(key!="A.csr"&&key!="D.csr"&&key!="C.csr"&&key!="G.csr")return 1;if(n<1||m<1||nz<0||!v||r[0]!=0||r[n]!=nz)return 1;auto&a=h469::matrices[key];if(a.row.empty()){a.n=n;a.m=m;a.row.assign(r,r+n+1);a.col.assign(c,c+nz);for(int i=0;i<n;i++){if(r[i]<0||r[i]>r[i+1]||r[i+1]>nz)return 1;int prev=-1;for(int j=r[i];j<r[i+1];j++){if(c[j]<=prev||c[j]>=m)return 1;prev=c[j];}}}else if(a.n!=n||a.m!=m||a.col.size()!=size_t(nz)||!std::equal(a.row.begin(),a.row.end(),r)||!std::equal(a.col.begin(),a.col.end(),c))return 1;h469::directMomentum[key]=v;return 0;}catch(...){return 1;}}

extern "C" const double* h477_flow(){auto&s=h469::session;return s&&s->acceptedReady?s->x.p:nullptr;}
extern "C" int h477_relax(double ur,int n,double*out){try{auto&s=h469::session;if(!s||!s->acceptedOld||s->acceptedReady||s->n!=n||!out||!(ur>0&&ur<=1))return 1;RUN(relax23_k,n,s->x.p,s->acceptedOld->p,ur);auto v=s->x.get();for(double a:v)if(!std::isfinite(a))return 1;std::copy(v.begin(),v.end(),out);s->acceptedReady=true;return 0;}catch(...){return 1;}}
