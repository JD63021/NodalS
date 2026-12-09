#define NODALS_BF3_LR
#include "../src/tet_assembly.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <iomanip>
#include <cstdlib>
using namespace tet;
int main(){std::mt19937_64 rng(731);std::uniform_real_distribution<double> v(-2,2),pos(0,1);double worst=0.;int cases=0;double base_s=0,lr_s=0;volatile double sink=0.;
 for(double stretch:{1.,.05,.001})for(int mask=1;mask<16;mask++)for(int state=0;state<5;state++){
  Work w{};V x[4]={{{0.,0.,0.}},{{1.,.12,.21}},{{.22,stretch,.31}},{{.11,.03*stretch,1.2}}}; // use a positive affine map even at small stretch
  x[1][1]*=stretch; if(!geometry(x,w.g))return 2;
  for(int i=0;i<4;i++)if(mask&(1<<i)){if(!face_geometry(x,i,w.f[w.nf]))return 2;w.opp[w.nf++]=i;}
  for(double &u:w.u)u=v(rng);for(double &n:w.nut)n=.01*pos(rng);
  Request r{};r.variant=1;r.fast_interior=2;r.p=Params{.000015,1.,1.,1.,1};if(state==0)r.p.gd=0.;if(state==1)r.p.supg=0.;if(state==2)r.p.pspg=0.;if(state==3){for(auto &u:w.u)u=0.;for(auto &n:w.nut)n=0.;}
  double a[entries]={},b[entries]={};auto generic=[&](){std::fill_n(a,entries,0.);for(int q=0;q<27;q++){Quad z;if(!prep(r,w,q,z))std::abort();for(int i=0;i<entries;i++)a[i]+=term(r,w,z,i,q);}};
  generic();if(!lr_cpu(r,w,b))return 3;
  for(int start:{0,144,192,240,288}){int end=start==0?144:start==144?192:start==192?240:start==240?288:304;double diff=0.,ref=0.;for(int i=start;i<end;i++){diff+=(a[i]-b[i])*(a[i]-b[i]);ref+=a[i]*a[i];}double err=sqrt(diff/std::max(ref,1e-300));worst=std::max(worst,err);if(!(err<3e-11)){std::cerr<<"FAIL mask "<<mask<<" state "<<state<<" stretch "<<stretch<<" block "<<start<<" err "<<err<<"\n";return 1;}}
  if(mask==1 && state==4){auto t=std::chrono::steady_clock::now();for(int l=0;l<1000;l++){generic();sink+=a[l%entries];}base_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();t=std::chrono::steady_clock::now();for(int l=0;l<1000;l++){lr_cpu(r,w,b);sink+=b[l%entries];}lr_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
  cases++;
 }
 std::cout<<std::setprecision(12)<<"PASS "<<cases<<" element states; max block relative error "<<worst<<"\nOne-face CPU microbenchmark 3000 assemblies: baseline "<<base_s<<" s, lowrank "<<lr_s<<" s; ratio "<<base_s/lr_s<<"\n";
}
