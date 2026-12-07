// H469a: hybrid H468 host assembly + native CUDA monolithic PCD.
// Compile as C++ for host-emulation, or as CUDA for native device execution.
#define H23_LIBRARY
#include "h23.cpp"
#include <fstream>
#include <limits>
#include <cstdio>

namespace h469 {
CSR load(const std::string& p) {
 std::ifstream f(p,std::ios::binary); int h[3]{};
 if(!f.read((char*)h,sizeof h)||h[0]<1||h[1]<1||h[2]<0)throw std::runtime_error("bad CSR header: "+p);
 CSR a; a.n=h[0];a.m=h[1];a.row.resize(a.n+1);a.col.resize(h[2]);a.val.resize(h[2]);a.diag.assign(a.n,0);
 auto rd=[&](auto&v){if(!f.read((char*)v.data(),v.size()*sizeof(v[0])))throw std::runtime_error("bad CSR payload: "+p);};
 rd(a.row);rd(a.col);rd(a.val);
 if(a.row.front()!=0||a.row.back()!=h[2])throw std::runtime_error("bad CSR row pointer: "+p);
 for(int i=0;i<a.n;i++){if(a.row[i]<0||a.row[i]>a.row[i+1]||a.row[i+1]>h[2])throw std::runtime_error("bad CSR row");int prev=-1;for(int k=a.row[i];k<a.row[i+1];k++){if(a.col[k]<=prev||a.col[k]>=a.m||!std::isfinite(a.val[k]))throw std::runtime_error("bad CSR entry: "+p);prev=a.col[k];if(prev==i)a.diag[i]=a.val[k];}}
 return a;
}
Vec readvec(const std::string&p,int n){std::ifstream f(p);Vec v(n);for(auto&x:v)if(!(f>>x)||!std::isfinite(x))throw std::runtime_error("bad vector: "+p);double z;if(f>>z)throw std::runtime_error("extra vector entries: "+p);return v;}
void save(const std::string&p,const Vec&v){std::ofstream f(p);f<<std::setprecision(17);for(double x:v)f<<x<<'\n';if(!f)throw std::runtime_error("cannot write "+p);}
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
Vec block_inverse(const CSR&a,int np){Vec out(9*np);Pattern pat(a);for(int j=0;j<np;j++){double q[3][6]={};for(int d=0;d<3;d++){q[d][3+d]=1;for(int e=0;e<3;e++){int k=pat.find(j+d*np,j+e*np);q[d][e]=k<0?0:a.val[k];}}for(int d=0;d<3;d++){int p=d;for(int e=d+1;e<3;e++)if(fabs(q[e][d])>fabs(q[p][d]))p=e;if(!(fabs(q[p][d])>0))throw std::runtime_error("singular momentum node block");for(int k=0;k<6;k++)std::swap(q[p][k],q[d][k]);double v=q[d][d];for(int k=0;k<6;k++)q[d][k]/=v;for(int e=0;e<3;e++)if(e!=d){v=q[e][d];for(int k=0;k<6;k++)q[e][k]-=v*q[d][k];}}for(int d=0;d<3;d++)for(int e=0;e<3;e++){double v=q[d][3+e];if(!std::isfinite(v))throw std::runtime_error("nonfinite block inverse");out[9*j+3*d+e]=v;}}return out;}
// Use the inherited NodalS native SA hierarchy and Galerkin refresh. Auxiliary
// Mp/Kp use one weighted Jacobi pre/post; S0 uses symmetric colored GS.
struct Vcycle {
 std::unique_ptr<MG> mg; std::vector<double> omegas; bool jac;
 Buf<double> rr, pp, ap, zz, sum; int n, cycles=0, pcgits=0, misses=0; double maxrel=0;
 Vcycle(Mat&a,const Sparse&host,bool j):jac(j),rr(a.pat.n),pp(a.pat.n),ap(a.pat.n),zz(a.pat.n),sum(1),n(a.pat.n){
  AMG seed(host,true,false);mg=std::make_unique<MG>(a,seed);for(auto*s=&seed;s;s=s->child.get()){double bound=0;for(int i=0;i<s->A.n;i++){double t=0;for(int k=s->A.row[i];k<s->A.row[i+1];k++)t+=fabs(s->A.val[k]/s->A.diag[i]);bound=std::max(bound,t);}omegas.push_back((4./3)/bound);}Buf<int>err(1);err.zero();mg->refresh(err);if(err.get()[0])throw std::runtime_error("native AMG diagonal/coarse factor failed");
 }
 void jac_cycle(MG&m,int l){if(!m.child){RUN(coarse23_k,1,m.A.pat.n,m.L.p,m.rhs.p,m.x.p);return;}m.x.zero();RUN(jac_k,m.A.pat.n,m.x.p,m.rhs.p,m.A.d.p,omegas[l]);m.r.copy(m.rhs);mv(m.A,m.x,m.r,-1,1);mv(*m.R,m.r,m.child->rhs);jac_cycle(*m.child,l+1);mv(*m.P,m.child->x,m.x,1,1);m.r.copy(m.rhs);mv(m.A,m.x,m.r,-1,1);RUN(jac_k,m.A.pat.n,m.x.p,m.r.p,m.A.d.p,omegas[l]);}
 void one(const double*b,double*x){RUN(assign_k,n,mg->rhs.p,b,1.);if(jac)jac_cycle(*mg,0);else mg->cycle();RUN(assign_k,n,x,mg->x.p,1.);cycles++;}
 void solve(const double*b,double*x,int fixed,double tol=0,int cap=100){
  RUN(assign_k,n,x,b,0.);if(tol==0){for(int i=0;i<fixed;i++){RUN(assign_k,n,rr.p,b,1.);matvec(mg->A,x,rr.p,-1,1);one(rr.p,zz.p);RUN(axpy23_k,n,x,zz.p,1.);}return;}
  RUN(assign_k,n,rr.p,b,1.);double bnorm=l2(n,b,sum);if(bnorm==0)return;double rel=1,rho0=0;int it=0;
  while(it<cap&&rel>tol){one(rr.p,zz.p);double rho=dotw(n,rr.p,zz.p,sum);if(!(rho>0&&std::isfinite(rho)))throw std::runtime_error("S0 PCG preconditioner not positive");if(it==0)pp.copy(zz);else{double beta=rho/rho0;RUN(assign_k,n,pp.p,pp.p,beta);RUN(axpy23_k,n,pp.p,zz.p,1.);}matvec(mg->A,pp.p,ap.p);double den=dotw(n,pp.p,ap.p,sum);if(!(den>0&&std::isfinite(den)))throw std::runtime_error("S0 PCG operator not positive");double alpha=rho/den;RUN(axpy23_k,n,x,pp.p,alpha);RUN(axpy23_k,n,rr.p,ap.p,-alpha);rho0=rho;it++;rel=l2(n,rr.p,sum)/bnorm;}
  RUN(assign_k,n,rr.p,b,1.);matvec(mg->A,x,rr.p,-1,1);rel=l2(n,rr.p,sum)/bnorm;if(!std::isfinite(rel))throw std::runtime_error("nonfinite S0 PCG");pcgits+=it;misses+=rel>tol*(1+1e-10);maxrel=std::max(maxrel,rel);
 }
};
struct Session {
 static constexpr int RESTART=30;
 std::string path;int np,nv,n;CSR mhost,rhost,khost,bhost;std::vector<int> interior,ii;Vec mask,kbd;
 std::unique_ptr<Mat>A,Ap,G,D,C,F,B,Bt,M,Ki,S0;std::unique_ptr<Coloring>col;std::unique_ptr<Buf<int>> intids;std::unique_ptr<Buf<double>> kboundary,kiR,kiX;
 std::unique_ptr<Vcycle>mgM,mgK,mgS;
 Buf<double> blockInv,b,x,r,t,sum,pr,pm,pf,pc,cor,cr;
 std::vector<std::unique_ptr<Buf<double>>> Vv,Z;
 int pairs=2,workpairs=0,auxcycles=1,schurcap=100,mode=0;double damp=.2,stol=0,w0=1,w1=1;bool preonly=false;int updates=0;
 explicit Session(const std::string&p):path(p),np(load(p+"/M.csr").n),nv(3*np),n(4*np),mhost(load(p+"/M.csr")),rhost(load(p+"/R.csr")),khost(load(p+"/K.csr")),bhost(load(p+"/B.csr")),ii(np,-1),mask(readvec(p+"/outlet.txt",np)),kbd(np),blockInv(9*np),b(n),x(n),r(n),t(n),sum(1),pr(np),pm(np),pf(np),pc(np),cor(n),cr(n){
  if(bhost.m!=nv||bhost.n!=np)throw std::runtime_error("H469 requires component-major 3*N velocity DOFs");
  M=newmat(mhost,true);mgM=std::make_unique<Vcycle>(*M,sparse(mhost),true);col=std::make_unique<Coloring>(M->pat);
  B=newmat(bhost);auto bt=trans(B->pat);auto map=transpose_map(B->pat,bt);Vec bv(map.size());for(size_t k=0;k<map.size();k++)bv[k]=bhost.val[map[k]];Bt=std::make_unique<Mat>(std::move(bt));Bt->v.put(bv);
  for(int i=0;i<np;i++){if(mask[i]==0){ii[i]=interior.size();interior.push_back(i);}else{if(mask[i]!=1||!(khost.diag[i]>0))throw std::runtime_error("bad auxiliary outlet mask/diagonal");kbd[i]=1/khost.diag[i];}}
  if(interior.empty()||interior.size()==size_t(np))throw std::runtime_error("Kp needs outlet and interior pressure nodes");
  Sparse ki(interior.size());for(int i:interior)for(int k=khost.row[i];k<khost.row[i+1];k++){int j=khost.col[k];if(ii[j]>=0&&khost.val[k]!=0)ki[ii[i]][ii[j]]=khost.val[k];}
  Ki=newmat(CSR(ki,ki.size()),true);mgK=std::make_unique<Vcycle>(*Ki,ki,true);intids=std::make_unique<Buf<int>>(interior);kboundary=std::make_unique<Buf<double>>(kbd);kiR=std::make_unique<Buf<double>>(interior.size());kiX=std::make_unique<Buf<double>>(interior.size());
  for(int j=0;j<=RESTART;j++){Vv.emplace_back(new Buf<double>(n));if(j<RESTART)Z.emplace_back(new Buf<double>(n));}
 }
 Mat& momentum(){return preonly?*Ap:*A;}
 void refresh(){
  CSR a=load(path+"/A.csr"),g=load(path+"/G.csr"),d=load(path+"/D.csr"),c=load(path+"/C.csr"),f=load(path+"/F.csr");
  auto checkshape=[](const CSR&m,int n,int p){if(m.n!=n||m.m!=p)throw std::runtime_error("block shape mismatch");};checkshape(a,nv,nv);checkshape(g,nv,np);checkshape(d,np,nv);checkshape(c,np,np);checkshape(f,np,np);
  update(A,a,true);update(G,g);update(D,d);update(C,c);CSR pa=preonly?load(path+"/Apre.csr"):a;checkshape(pa,nv,nv);if(preonly)update(Ap,pa,true);blockInv.put(block_inverse(pa,np));
  // Audit all actual momentum couplings against the constant mass-graph coloring.
  auto ids=col->ids->get();std::vector<int> colors(np);for(size_t k=0;k+1<col->off.size();k++)for(int j=col->off[k];j<col->off[k+1];j++)colors[ids[j]]=k;
  for(int i=0;i<nv;i++)for(int k=pa.row[i];k<pa.row[i+1];k++){int j=pa.col[k];if(pa.val[k]!=0&&i%np!=j%np&&colors[i%np]==colors[j%np])throw std::runtime_error("invalid node-block coloring");}
  Buf<int>err(1);err.zero();auto& am=momentum();RUN(diag_k,nv,am.di.p,am.v.p,am.d.p,err.p);if(err.get()[0])throw std::runtime_error("bad momentum diagonal");
  // Auxiliary boundary restriction, NOT a constraint on physical pressure.
  auto fs=sparse(f);for(int i=0;i<np;i++)for(int k=rhost.row[i];k<rhost.row[i+1];k++)fs[i][rhost.col[k]]+=rhost.val[k];for(int i=0;i<np;i++){for(auto it=fs[i].begin();it!=fs[i].end();){if((mask[i]||mask[it->first])&&it->first!=i)it=fs[i].erase(it);else ++it;}}update(F,CSR(fs,np));
  mgS.reset();if(!S0)S0=std::make_unique<Mat>(symbolic(B->pat,Bt->pat,&C->pat),true,true);multiply(*S0,*B,*B,&am.d,C.get());auto sv=S0->v.get();mgS=std::make_unique<Vcycle>(*S0,S0->pat.sparse(sv),false);
  mgM->cycles=mgK->cycles=0;workpairs=0;
  Vec rhs=readvec(path+"/f.txt",nv),rhsP=readvec(path+"/g.txt",np);rhs.insert(rhs.end(),rhsP.begin(),rhsP.end());b.put(rhs);x.put(readvec(path+"/x0.txt",n));auto scale=readvec(path+"/scales.txt",2);if(!(scale[0]>0&&scale[1]>0))throw std::runtime_error("invalid block scales");w0=1/scale[0];w1=1/scale[1];updates++;
 }
 void H(const double*v,double*y){matvec(*A,v,y);matvec(*G,v+nv,y,1,1);matvec(*D,v,y+nv);matvec(*C,v+nv,y+nv,-1,1);}
 void residual(const double*v,double*y){H(v,y);RUN(assign_k,n,y,y,-1.);RUN(axpy23_k,n,y,b.p,1.);}
 double dot(const double*a,const double*b_){return dotw(n,a,b_,sum,nv,w0,w1);}
 double normw(const double*a){return sqrt(dot(a,a));}
 void av(const double*rhs,double*u){RUN(assign_k,nv,u,rhs,0.);auto&am=momentum();int nc=col->off.size()-1;for(int pair=0;pair<pairs;pair++){for(int pass=0;pass<2;pass++)for(int k=0;k<nc;k++){int j=pass?nc-1-k:k;RUN(blockgs_k,col->off[j+1]-col->off[j],col->ids->p+col->off[j],np,am.view(),blockInv.p,rhs,u,damp);}workpairs++;}}
 void pcd(const double*rhs,double*p){mgM->solve(rhs,pm.p,auxcycles);matvec(*F,pm.p,pf.p);RUN(gather_k,intids->n,intids->p,pf.p,kiR->p);mgK->solve(kiR->p,kiX->p,auxcycles);RUN(boundary_k,np,pf.p,kboundary->p,p);RUN(scatter_k,intids->n,intids->p,kiX->p,p);}
 void schur(const double*rhs,double*z){RUN(assign_k,np,pr.p,rhs+nv,-1.);mgS->solve(pr.p,z+nv,1,stol,schurcap);matvec(*Bt,z+nv,z,-1);RUN(divide_k,nv,momentum().d.p,z);}
 void pre(const double*rhs,double*z){av(rhs,z);RUN(assign_k,np,pr.p,rhs+nv,-1.);matvec(*D,z,pr.p,1,1);pcd(pr.p,z+nv);if(mode==0){H(z,cr.p);RUN(assign_k,n,cr.p,cr.p,-1.);RUN(axpy23_k,n,cr.p,rhs,1.);schur(cr.p,cor.p);RUN(axpy23_k,n,z,cor.p,1.);}}
 void solve(double tol,int cap,double*report){
  residual(x.p,r.p);double r0=normw(r.p),rn=r0,goal=std::max(1e-13,tol*r0);int its=0;
  while(rn>goal&&its<cap){RUN(assign_k,n,Vv[0]->p,r.p,1/rn);double h[RESTART+1][RESTART]={},cs[RESTART]={},sn[RESTART]={},gg[RESTART+1]={};gg[0]=rn;int m=0;
   for(int j=0;j<RESTART&&its<cap;j++){pre(Vv[j]->p,Z[j]->p);H(Z[j]->p,t.p);for(int pass=0;pass<2;pass++)for(int i=0;i<=j;i++){double a=dot(t.p,Vv[i]->p);h[i][j]+=a;RUN(axpy23_k,n,t.p,Vv[i]->p,-a);}double sub=h[j+1][j]=normw(t.p);if(sub>1e-25)RUN(assign_k,n,Vv[j+1]->p,t.p,1/sub);for(int i=0;i<j;i++){double a=h[i][j],d=h[i+1][j];h[i][j]=cs[i]*a+sn[i]*d;h[i+1][j]=-sn[i]*a+cs[i]*d;}double q=hypot(h[j][j],h[j+1][j]);if(!(q>0&&std::isfinite(q)))throw std::runtime_error("FGMRES breakdown");cs[j]=h[j][j]/q;sn[j]=h[j+1][j]/q;h[j][j]=q;h[j+1][j]=0;gg[j+1]=-sn[j]*gg[j];gg[j]*=cs[j];its++;m=j+1;if(fabs(gg[j+1])<=goal||sub<=1e-25)break;}
   double y[RESTART]={};for(int i=m-1;i>=0;i--){y[i]=gg[i];for(int j=i+1;j<m;j++)y[i]-=h[i][j]*y[j];y[i]/=h[i][i];}for(int j=0;j<m;j++)RUN(axpy23_k,n,x.p,Z[j]->p,y[j]);residual(x.p,r.p);rn=normw(r.p);if(!std::isfinite(rn))throw std::runtime_error("FGMRES nonfinite residual");
  }
  save(path+"/h469_before.txt",x.get());double drop=rn/std::max(r0,1e-300);schur(r.p,cor.p);H(cor.p,t.p);double den=dotw(np,t.p+nv,t.p+nv,sum),num=dotw(np,r.p+nv,t.p+nv,sum);double alpha=std::max(0.,std::min(1.,num/std::max(den,1e-300)));RUN(axpy23_k,n,x.p,cor.p,alpha);residual(x.p,r.p);double fin=normw(r.p);auto host=x.get();for(double a:host)if(!std::isfinite(a))throw std::runtime_error("nonfinite answer");save(path+"/answer.txt",host);
  report[0]=its;report[1]=drop;report[2]=alpha;report[3]=workpairs;report[4]=mgM->cycles+mgK->cycles;report[5]=mgS->cycles;report[6]=mgS->pcgits;report[7]=mgS->misses;report[8]=mgS->maxrel;report[9]=col->off.size()-1;report[10]=r0;report[11]=fin;report[12]=allocated/1048576.;report[13]=updates;report[14]=allocations;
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
