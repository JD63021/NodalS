// Standalone benchmark of frozen compact momentum; reuse production GPU GS kernel.
#include "src/simple_native.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <numeric>
#ifdef __CUDACC__
#define K __global__
#define LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define RUN(k,n,...) do{if((n)>0){k<<<((n)+127)/128,128>>>(n,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
#else
#define K inline
#define LOOP(n) for(int i=0;i<(n);i++)
#endif
namespace mb {
using namespace smp;
K void jac(int n,View<double>A,const double*b,const double*d,const double*x,double*y,double w){LOOP(n){double r=b[i];for(int k=A.r[i];k<A.r[i+1];k++)r-=A.v[k]*x[A.c[k]];y[i]=x[i]+w*r/d[i];}}
#ifndef __CUDACC__
void cpu_run(Desc A,const int*off,int nc,const int*ids,const double*b,const double*d,double*x,int mode,int nt,int parts,int sweeps,int exchange,double w,const std::vector<int>&halo,double*old){
 int n=A.n/3;
 if(mode==0){
 #pragma omp parallel num_threads(nt)
 {for(int a=0;a<3;a++)for(int s=0;s<sweeps;s++)for(int c=0;c<nc;c++){
 #pragma omp for schedule(static)
 for(int i=off[c];i<off[c+1];i++){int row=a*n+ids[i];double r=b[row];for(int k=A.r[row];k<A.r[row+1];k++)r-=A.v[k]*x[A.c[k]];x[row]+=w*r/d[row];}
 }}
 }else if(mode==1){
 #pragma omp parallel num_threads(nt)
 {for(int a=0;a<3;a++)for(int s=0;s<sweeps;s+=exchange){
 #pragma omp for schedule(static)
 for(int j=0;j<(int)halo.size();j++){int i=halo[j];old[a*n+i]=x[a*n+i];}
 #pragma omp for schedule(static)
 for(int part=0;part<parts;part++){int lo=a*n+(int)((long long)n*part/parts),hi=a*n+(int)((long long)n*(part+1)/parts);for(int ss=s;ss<std::min(s+exchange,sweeps);ss++)for(int row=lo;row<hi;row++){double r=b[row];for(int k=A.r[row];k<A.r[row+1];k++){int col=A.c[k];r-=A.v[k]*(col>=lo&&col<hi?x[col]:old[col]);}x[row]+=w*r/d[row];}}
 }}
 }else throw std::runtime_error("CPU mode must be color or halo");
}
#endif
}
extern "C" int momentum_bench(smp::Desc A,const int*off,int nc,const int*ids,const double*b,const double*d,const double*x0,double*out,int mode,int nt,int parts,int sweeps,int exchange,int repeats,double w,double*stats,char*msg,int cap){try{
 using namespace smp;int n=A.n/3;if(A.n!=A.m||A.n%3||n<parts||sweeps<1||exchange<1||repeats<1||nt<1)throw std::runtime_error("bad dimensions/settings");auto begin=Clock::now();std::vector<double>times;double io=0;
#ifdef __CUDACC__
 if(mode!=0&&mode!=2)throw std::runtime_error("GPU mode must be color or Jacobi");Mat<double>M(A);Buf<double>B(A.n,b),D(A.n,d),X(A.n,x0),Y(mode==2?A.n:0),I(0);Buf<int>Id(n,ids);sync();stats[0]=elapsed(begin);double*result=X.p;
 for(int rep=-1;rep<repeats;rep++){auto t=Clock::now();X.set(x0);sync();double input=elapsed(t);t=Clock::now();if(mode==0){for(int a=0;a<3;a++)for(int s=0;s<sweeps;s++)for(int c=0;c<nc;c++)RUN(gs,off[c+1]-off[c],M.view(),Id.p+off[c],n,I.p,D.p,B.p,X.p,w,a);result=X.p;}else{double*cur=X.p,*next=Y.p;for(int s=0;s<sweeps;s++){RUN(mb::jac,A.n,M.view(),B.p,D.p,cur,next,w);std::swap(cur,next);}result=cur;}sync();double dt=elapsed(t);t=Clock::now();ck(cudaMemcpy(out,result,size_t(A.n)*8,cudaMemcpyDeviceToHost));double output=elapsed(t);if(rep>=0){times.push_back(dt);io+=input+output;}}
 stats[4]=0;stats[5]=1;
#else
 std::vector<int>halo;std::vector<double>old(mode==1?A.n:0),x(A.n);if(mode==1){std::vector<unsigned char>flag(n,0);for(int part=0;part<parts;part++)for(int a=0;a<3;a++){int lo=a*n+(int)((long long)n*part/parts),hi=a*n+(int)((long long)n*(part+1)/parts);for(int row=lo;row<hi;row++)for(int k=A.r[row];k<A.r[row+1];k++){int col=A.c[k];if(col/n!=a)throw std::runtime_error("halo requires compact block-diagonal A");if(col<lo||col>=hi)flag[col%n]=1;}}for(int i=0;i<n;i++)if(flag[i])halo.push_back(i);}
 stats[0]=elapsed(begin);stats[4]=halo.size();int actual=1;
 #pragma omp parallel num_threads(nt)
 {
 #pragma omp single
 {actual=omp_get_num_threads();}
 }
 stats[5]=actual;
 for(int rep=-1;rep<repeats;rep++){std::copy(x0,x0+A.n,x.begin());auto t=Clock::now();mb::cpu_run(A,off,nc,ids,b,d,x.data(),mode,nt,parts,sweeps,exchange,w,halo,old.data());double dt=elapsed(t);if(rep>=0)times.push_back(dt);}
 std::copy(x.begin(),x.end(),out);
#endif
 std::sort(times.begin(),times.end());stats[1]=times[times.size()/2];stats[2]=times.front();stats[3]=io/repeats;return 0;
 }catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
