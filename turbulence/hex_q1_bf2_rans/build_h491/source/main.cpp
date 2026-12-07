#include "hex_mesh.hpp"
#include "q1q1_element.hpp"
#include <superlu/slu_ddefs.h>
#include <iostream>
#include <iomanip>
#include <limits>
#include <filesystem>
using namespace hx;
using Vec=std::vector<double>;using Sparse=std::vector<std::map<int,double>>;
const double gp[3]={-0.774596669241483377,0,0.774596669241483377},gw[3]={5./9,8./9,5./9};
struct System{Sparse H,B;Vec b;double vol=0,area[4]={},detmin=1e100;int nv=0;};
struct Solver{Mesh m;int N,nv=0;std::vector<int> ids;std::vector<std::vector<Face>> faces;double nu=.05;V inletVelocity{{0,0,1}};bool rowsum_control=false;
 Solver(Mesh mesh):m(std::move(mesh)),N(m.x.size()),ids(3*N,-1),faces(m.h.size()){
  std::vector<bool> wall(N);for(auto f:m.f){faces[f.owner].push_back(f);if(f.tag==3)for(auto j:f.nodes)wall[j]=true;}
  for(int a=0;a<3;a++)for(int i=0;i<N;i++)if(!wall[i])ids[a*N+i]=nv++;
 }
 System assemble(const Vec&x){System S;S.nv=nv;S.H.resize(nv+N);S.B.resize(N);S.b.resize(nv+N);
  for(int e=0;e<(int)m.h.size();e++){auto h=m.h[e];V X[8],U[8]={};int id[32];for(int i=0;i<8;i++){X[i]=m.x[h[i]];for(int a=0;a<3;a++){id[8*a+i]=ids[a*N+h[i]];if(id[8*a+i]>=0)U[i][a]=x[id[8*a+i]];}id[24+i]=nv+h[i];}
   Local L;for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){Q q;if(!geometry(X,{{gp[a],gp[b],gp[c]}},q))throw std::runtime_error("negative Jacobian");double w=gw[a]*gw[b]*gw[c]*q.det;S.detmin=std::min(S.detmin,q.det);S.vol+=w;V wind{};for(int i=0;i<8;i++)for(int d=0;d<3;d++)wind[d]+=q.N[i]*U[i][d];volume(L,q,wind,nu,w,rowsum_control);}
   for(auto f:faces[e])for(int a=0;a<3;a++)for(int b=0;b<3;b++){V r{};r[f.axis]=f.sign;r[(f.axis+1)%3]=gp[a];r[(f.axis+2)%3]=gp[b];Q q;if(!geometry(X,r,q))throw std::runtime_error("negative face Jacobian");V n;for(int d=0;d<3;d++)n[d]=f.sign*q.I[f.axis][d];double norm=sqrt(dot(n,n));for(int d=0;d<3;d++)n[d]/=norm;double w=gw[a]*gw[b]*q.det*norm;S.area[f.tag]+=w;if(f.tag==1)inlet(L,q,n,{{0,0,1}},nu,w);}
   for(int i=0;i<32;i++)if(id[i]>=0){S.b[id[i]]+=L.rhs[i];for(int j=0;j<32;j++)if(id[j]>=0&&L.H[i][j]!=0)S.H[id[i]][id[j]]+=L.H[i][j];}
   for(int i=0;i<8;i++)for(int j=0;j<24;j++)if(id[j]>=0&&L.B[i][j]!=0)S.B[h[i]][id[j]]+=L.B[i][j];
  }return S;
 }
};
Vec matvec(const Sparse&A,const Vec&x){Vec y(A.size());for(int i=0;i<(int)A.size();i++)for(auto [j,v]:A[i])y[i]+=v*x[j];return y;}
double residual(const System&S,const Vec&x){auto y=matvec(S.H,x);double r[2]={},b[2]={};for(int i=0;i<(int)y.size();i++){int k=i>=S.nv;r[k]+=pow(y[i]-S.b[i],2);b[k]+=S.b[i]*S.b[i];}return std::max(sqrt(r[0]/std::max(b[0],1e-60)),sqrt(r[1]/std::max(b[1],1e-60)));}
Vec lu(const System&S){int n=S.H.size();std::vector<int> col(n+1),row;Vec val;Sparse transpose(n);for(int i=0;i<n;i++)for(auto [j,v]:S.H[i])if(v!=0)transpose[j][i]=v;for(int j=0;j<n;j++){col[j]=row.size();for(auto [i,v]:transpose[j]){row.push_back(i);val.push_back(v);}}col[n]=row.size();Vec x=S.b;SuperMatrix A,B,L,U;dCreate_CompCol_Matrix(&A,n,n,val.size(),val.data(),row.data(),col.data(),SLU_NC,SLU_D,SLU_GE);dCreate_Dense_Matrix(&B,n,1,x.data(),n,SLU_DN,SLU_D,SLU_GE);std::vector<int> pc(n),pr(n);superlu_options_t opt;set_default_options(&opt);opt.ColPerm=COLAMD;opt.PrintStat=NO;SuperLUStat_t stat;StatInit(&stat);int info;dgssv(&opt,&A,pc.data(),pr.data(),&L,&U,&B,&stat,&info);StatFree(&stat);Destroy_SuperMatrix_Store(&A);Destroy_SuperMatrix_Store(&B);Destroy_SuperNode_Matrix(&L);Destroy_CompCol_Matrix(&U);if(info)throw std::runtime_error("SuperLU failed "+std::to_string(info));return x;}
void savevec(const std::string&p,const Vec&x){std::ofstream f(p);f<<std::setprecision(17);for(double v:x)f<<v<<'\n';}
void savemat(const std::string&p,const Sparse&A,int cols){std::ofstream f(p);size_t n=0;for(auto&r:A)for(auto [j,v]:r)if(v!=0)n++;f<<"%%MatrixMarket matrix coordinate real general\n"<<A.size()<<' '<<cols<<' '<<n<<'\n'<<std::setprecision(17);for(int i=0;i<(int)A.size();i++)for(auto[j,v]:A[i])if(v!=0)f<<i+1<<' '<<j+1<<' '<<v<<'\n';}
void geometry_test(){V X[8]={{{0,0,0}},{{1,0,0}},{{1,1,0}},{{0,1,0}},{{0,0,1}},{{1,0,1}},{{1,1,1}},{{0,1,1}}};Q q;geometry(X,{{.2,-.3,.4}},q);double tm,tc;stabilization(q,{{0,0,0}},.05,true,tm,tc);if(fabs(tm-1/(24*sqrt(3.)*.05))>1e-12||fabs(tc-2*sqrt(3.)*.05)>1e-12)throw std::runtime_error("cube tau test failed");X[6]={{1.2,.93,1.17}};double err=0;for(double a:gp)for(double b:gp)for(double c:gp){if(!geometry(X,{{a,b,c}},q))throw std::runtime_error("bad distorted geometry");double sn=0;for(double v:q.N)sn+=v;err=std::max(err,fabs(sn-1));for(int d=0;d<3;d++){double g=0;for(int i=0;i<8;i++)g+=q.grad[i][d];err=std::max(err,fabs(g));for(int e=0;e<3;e++){double g1=0,h=0;for(int i=0;i<8;i++){g1+=X[i][e]*q.grad[i][d];h+=q.H[i][d][e];}err=std::max(err,fabs(g1-(d==e)));err=std::max(err,fabs(h));for(int k=0;k<3;k++){double hh=0;for(int i=0;i<8;i++)hh+=X[i][k]*q.H[i][d][e];err=std::max(err,fabs(hh));}}}}if(err>1e-12)throw std::runtime_error("geometry identities failed");std::cout<<"H1_GEOMETRY PASS distorted_identity_max="<<err<<" cube_tauM="<<tm<<" cube_tauC="<<tc<<'\n';}
#include "mms_test.inc"
int main(int argc,char**argv){try{std::cout<<std::setprecision(12);geometry_test();if(argc==1){mms_test(false);mms_test(true);return 0;}if(argc<4)throw std::runtime_error("usage: nodals_hex_h1 mesh outdir frozen_vector|zero [nu] [m6|rowsum_control]");Solver solver(read_mesh(argv[1]));std::string out=argv[2],mode=argv[3];if(argc>4)solver.nu=std::stod(argv[4]);if(!(solver.nu>0))throw std::runtime_error("nu must be positive");if(argc>5){std::string t=argv[5];if(t!="m6"&&t!="rowsum_control")throw std::runtime_error("unknown metric convention");solver.rowsum_control=t=="rowsum_control";}std::filesystem::create_directories(out);Vec x(solver.nv+solver.N);if(mode!="zero"){std::ifstream f(mode);for(double&v:x)if(!(f>>v))throw std::runtime_error("invalid frozen vector");}auto S=solver.assemble(x);std::cout<<"H1_MESH nodes="<<solver.N<<" hex="<<solver.m.h.size()<<" nv="<<solver.nv<<" total="<<x.size()<<" volume="<<S.vol<<" inlet="<<S.area[1]<<" outlet="<<S.area[2]<<" wall="<<S.area[3]<<" detmin="<<S.detmin<<" metric="<<(solver.rowsum_control?"rowsum_control":"m6")<<'\n';
 if(mode!="zero"){savemat(out+"/H.mtx",S.H,x.size());savemat(out+"/B.mtx",S.B,solver.nv);savevec(out+"/rhs.txt",S.b);auto y=lu(S);savevec(out+"/solution.txt",y);std::cout<<"H1_FROZEN_LU rel="<<residual(S,y)<<'\n';return 0;}
 double r=1;int it=0;for(;it<50;it++){if(it)S=solver.assemble(x);r=residual(S,x);std::cout<<"H1_PICARD it="<<it<<" rel="<<r<<std::endl;if(r<1e-10)break;auto y=lu(S);for(size_t i=0;i<x.size();i++)x[i]=.7*y[i]+.3*x[i];}savevec(out+"/solution.txt",x);std::cout<<"H1_NONLINEAR "<<(r<1e-10?"PASS":"FAIL")<<" it="<<it<<" rel="<<r<<'\n';return r<1e-10?0:2;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
