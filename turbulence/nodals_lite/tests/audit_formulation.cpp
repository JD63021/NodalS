#define NODALS_BF3_LR
#define NODALS_BF3_STAB
#ifndef AUDIT_FP64_LOW_RANK
#define NODALS_BF3_FULL32
#endif
#include "src/tet_assembly.hpp"
#include <algorithm>
#include <iostream>
#include <array>
#include <iomanip>
#include <fstream>
#include <cstdlib>
using namespace tet;
int main(int argc,char**argv){
 const int mode=argc>1?std::atoi(argv[1]):0;
 if(mode<0||mode>7)return 9;
 std::ofstream out;if(argc>2){out.open(argv[2]);out<<std::setprecision(17);}
 double worst64=0,worst32=0,worststatic=0,worstmatch=0,worstbulk=0;int count=0;
 for(double h:{1.,.1,.01,.001,1.e-5,1.e-6}){
  V x[4]={{{0.,0.,h}},{{0.,0.,0.}},{{1.,0.,0.}},{{.2,1.,0.}}};std::swap(x[2],x[3]);
  Geo gg;if(!geometry(x,gg))return 10;
  std::array<int,4> perm={0,1,2,3};double ref[304]={},rf[304]={},rs[304]={};bool first=true;
  do {Work w{};V xp[4];for(int j=0;j<4;j++){xp[j]=x[perm[j]];w.nut[j]=.001*(1.+.2*perm[j]);for(int a=0;a<3;a++)w.u[4*a+j]=.2+.17*a+.31*perm[j];}
#ifdef ORIGINAL_SOURCE
   if(!geometry(xp,w.g))continue;
#else
   if(!geometry(xp,w.g,mode))continue;
#endif
   int opp=int(std::find(perm.begin(),perm.end(),0)-perm.begin());w.nf=1;w.opp[0]=opp;if(!face_geometry(xp,opp,w.f[0]))return 11;
   Request r{};r.variant=1;r.p={1e-5,1.,1.,1.,1};
#ifndef ORIGINAL_SOURCE
   r.p.formulation=mode;
#endif
   double a[304]={},b[304]={},s[304]={},aa[304]={},bb[304]={},ss[304]={};
   for(int q=0;q<27;q++){Quad z;if(!prep(r,w,q,z))return 12;for(int k=0;k<304;k++)a[k]+=term(r,w,z,k,q);}if(!lr_cpu(r,w,b))return 13;
   r.variant=2;for(int q=0;q<36;q++){Quad z;if(!prep(r,w,q,z))return 14;for(int k=0;k<304;k++)s[k]+=term(r,w,z,k,q);}
   if(out)for(int k=0;k<304;k++)out<<a[k]<<" "<<b[k]<<" "<<s[k]<<"\n";
   auto vel=[&](int i){return i/4*4+perm[i%4];};
   for(int k=0;k<304;k++){int v=k;if(k<144)v=12*vel(k/12)+vel(k%12);else if(k<240){int off=k<192?144:192;v=off+12*perm[(k-off)/12]+vel((k-off)%12);}else if(k<288)v=240+4*vel((k-240)/4)+perm[(k-240)%4];else v=288+4*perm[(k-288)/4]+perm[(k-288)%4];aa[v]=a[k];bb[v]=b[k];ss[v]=s[k];}
   if(first){std::copy_n(aa,304,ref);std::copy_n(bb,304,rf);std::copy_n(ss,304,rs);first=false;}
   auto diff=[](double *a,double *b){double worst=0;int bounds[]={0,144,192,240,288,304};for(int i=0;i<5;i++){double n=0,d=0;for(int j=bounds[i];j<bounds[i+1];j++){n+=(a[j]-b[j])*(a[j]-b[j]);d+=b[j]*b[j];}if(d>1e-50)worst=std::max(worst,sqrt(n/d));else if(n>1e-50)worst=1e100;}return worst;};
   worst64=std::max(worst64,diff(aa,ref));worst32=std::max(worst32,diff(bb,rf));worststatic=std::max(worststatic,diff(ss,rs));worstmatch=std::max(worstmatch,diff(bb,aa));count++;
   // The production four-point optimized bulk routes must agree with generic assembly.
   w.nf=0;r.variant=1;double bulk[304]={},fast[304]={},moment[304]={};MomentQuad mq[4];MomentData mm{};
   for(int q=0;q<4;q++){Quad z;BulkQuad bz;if(!prep(r,w,q,z)||!bulk_prep(r,w,q,bz)||!moment_q(r,w,q,mq[q]))return 15;for(int k=0;k<304;k++){bulk[k]+=term(r,w,z,k,q);fast[k]+=bulk_term(r,w,bz,k);}}
   for(int k=0;k<16;k++)moment_pair(w,mq,mm,k);for(int k=0;k<304;k++)moment[k]=moment_entry(r,w,mm,k);
   worstbulk=std::max(worstbulk,std::max(diff(fast,bulk),diff(moment,bulk)));
  }while(std::next_permutation(perm.begin(),perm.end()));
 }
 #ifdef AUDIT_FP64_LOW_RANK
 const char* label="lowrank FP64";
#else
 const char* label="full32";
#endif
 std::cout<<std::setprecision(9)<<"Mode "<<mode<<" permutations "<<count<<" generic FP64 "<<worst64<<" "<<label<<" "<<worst32<<" static FP64 "<<worststatic<<" optimized/generic "<<worstmatch<<" bulk/generic "<<worstbulk<<"\n";
 return !(count==72&&worstbulk<1e-10&&worstmatch<1e-4&&((mode&5)|| (worst64<1e-10&&worststatic<1e-10&&worst32<1e-4)));
}
