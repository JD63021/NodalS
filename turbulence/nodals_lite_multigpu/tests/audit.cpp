#include "../src/tet_assembly.hpp"
#include <fstream>
#include <iostream>
#include <vector>
#include <set>
#include <stdexcept>
#include <string>
#include <iomanip>
#include <algorithm>
using namespace tet;
template<class T>void read(std::ifstream& f,T* p,size_t n){f.read(reinterpret_cast<char*>(p),n*sizeof(T));if(!f)throw std::runtime_error("read failed");}
template<class T>void write(std::ofstream& f,const T* p,size_t n){f.write(reinterpret_cast<const char*>(p),n*sizeof(T));if(!f)throw std::runtime_error("write failed");}
struct Mat {int nr,nc;std::vector<int> row,col;std::vector<double> val;Mat(int n,int m,const std::vector<std::set<int>>& s):nr(n),nc(m){row.push_back(0);for(auto& r:s){col.insert(col.end(),r.begin(),r.end());row.push_back(col.size());}val.resize(col.size());}CSR view(){return{nr,nc,row.data(),col.data(),val.data()};}void dump(std::ofstream& f){int sz=col.size();write(f,&sz,1);write(f,row.data(),row.size());write(f,col.data(),col.size());write(f,val.data(),val.size());}};
#ifdef __CUDACC__
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Device {std::vector<void*> ptr;~Device(){for(void* p:ptr)cudaFree(p);}template<class T>T* copy(const std::vector<T>& v){T* p=nullptr;if(v.empty())return p;check(cudaMalloc((void**)&p,v.size()*sizeof(T)));ptr.push_back(p);check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}template<class T>void get(std::vector<T>& v,const T*p){if(!v.empty())check(cudaMemcpy(v.data(),p,v.size()*sizeof(T),cudaMemcpyDeviceToHost));}CSR mat(Mat& m){return{m.nr,m.nc,copy(m.row),copy(m.col),copy(m.val)};}};
#endif
int main(int argc,char**argv){try{if(argc!=4)throw std::runtime_error("usage audit input.bin output.bin cpu|gpu");std::ifstream f(argv[1],std::ios::binary);int n,e,bf;double p[4];read(f,&n,1);read(f,&e,1);read(f,&bf,1);read(f,p,4);std::vector<V>x(n);std::vector<Cell>c(e);std::vector<double>u(3*n),nut(n),k(n),rhs(3*n);std::vector<WallState> states(4*e);std::vector<int>err(1);read(f,x.data(),n);read(f,c.data(),e);read(f,u.data(),3*n);read(f,nut.data(),n);read(f,k.data(),n);std::vector<std::set<int>> aa(3*n),bb(n),gg(3*n),cc(n);int walls=0;double flux_basis=0,trace_other=0,grad_sum=0,centroid_error=0;for(auto& t:c){V X[4];for(int i=0;i<4;i++)X[i]=x[t.node[i]];Geo q;if(!geometry(X,q))throw std::runtime_error("bad geometry");for(int d=0;d<3;d++){double z=0;for(int j=0;j<4;j++)z+=q.g[j][d];grad_sum=std::max(grad_sum,std::abs(z));}Face fs[4];int nf=0;for(int a=0;a<4;a++)if(t.mask&(1<<a)){if(!face_geometry(X,a,fs[nf++]))throw std::runtime_error("bad wall");walls++;}if(bf)for(int a=0;a<4;a++){Face F;face_geometry(X,a,F);double N[4]={};for(int j=0;j<3;j++)N[F.local[j]]=1./3;Basis b[12];basis(q,fs,nf,N,b);for(int i=0;i<12;i++){V base{};base[i/4]=N[i%4];if(!(t.mask&(1<<a)))trace_other=std::max(trace_other,sqrt(dot(sub(b[i].v,base),sub(b[i].v,base))));else{double mean=(i%4==a?0.:F.n[i/4]/3);double correction=dot(sub(b[i].v,base),F.n)*.45;flux_basis=std::max(flux_basis,std::abs(mean+correction));}}}for(int i:t.node)for(int j:t.node){cc[i].insert(j);for(int a=0;a<3;a++){bb[i].insert(a*n+j);gg[a*n+i].insert(j);for(int b=0;b<3;b++)aa[a*n+i].insert(b*n+j);}}}Mat A(3*n,3*n,aa),B(n,3*n,bb),D(n,3*n,bb),G(3*n,n,gg),C(n,n,cc);Request r{e,n,c.data(),x.data(),u.data(),nut.data(),k.data(),{p[0],p[1],p[2],p[3],bf},A.view(),B.view(),D.view(),G.view(),C.view(),rhs.data(),states.data(),err.data()};std::string mode=argv[3];if(mode=="cpu")assemble_cpu(r);else if(mode=="gpu"){
#ifdef __CUDACC__
Device d;Request z=r;z.cells=d.copy(c);z.points=d.copy(x);z.u=d.copy(u);z.nut=d.copy(nut);z.k=d.copy(k);z.A=d.mat(A);z.B=d.mat(B);z.D=d.mat(D);z.G=d.mat(G);z.C=d.mat(C);z.rhs=d.copy(rhs);z.states=d.copy(states);z.err=d.copy(err);check(assemble_cuda(z));check(cudaDeviceSynchronize());d.get(A.val,z.A.val);d.get(B.val,z.B.val);d.get(D.val,z.D.val);d.get(G.val,z.G.val);d.get(C.val,z.C.val);d.get(rhs,z.rhs);d.get(states,z.states);d.get(err,z.err);
#else
throw std::runtime_error("GPU not compiled");
#endif
}else throw std::runtime_error("bad mode");if(err[0])throw std::runtime_error("assembly failure");if(grad_sum>1e-10||flux_basis>1e-12||trace_other>1e-12)throw std::runtime_error("basis audit failed");std::ofstream out(argv[2],std::ios::binary);for(Mat* m:{&A,&B,&D,&G,&C})m->dump(out);write(out,rhs.data(),rhs.size());write(out,states.data(),states.size());std::cout<<std::setprecision(16)<<"PASS "<<mode<<" cells="<<e<<" nodes="<<n<<" walls="<<walls<<" grad_sum="<<grad_sum<<" wall_basis_mean_normal="<<flux_basis<<" nonwall_trace_error="<<trace_other<<" nnz_A="<<A.val.size()<<"\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
