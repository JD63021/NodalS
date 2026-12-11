// Self-contained CPU audit: scalar baseline/direct and dedicated nut projection.
// No external AMG or Python native library dependencies.
#define NODALS_SCALAR_DIRECT
#include "src/rans_native.cpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <iomanip>
using namespace tet;
static double rel(const double*a,const double*b,int n){double num=0,den=0;for(int i=0;i<n;i++){if(!std::isfinite(a[i])||!std::isfinite(b[i]))return INFINITY;num+=(a[i]-b[i])*(a[i]-b[i]);den+=b[i]*b[i];}return sqrt(num/fmax(den,1e-300));}
int main(){double worst=0,proj=0,permworst=0;int count=0;
 for(int mode=0;mode<8;mode++)for(double h:{1.,.01,1.e-5,1.e-6})for(int physmask:{0,1,3,15}){
  V X[4]={{{0,0,0}},{{1,0,0}},{{.2,1,0}},{{.1,.2,h}}};
  double U[12],K[4],T[4],nut[4]={};for(int j=0;j<4;j++){K[j]=.03+.01*j;T[j]=.1+.002*j;for(int a=0;a<3;a++)U[4*a+j]=.1+.03*a+.05*j;}
  std::array<int,4> p={0,1,2,3};double ref[44]={};bool first=true;
  do{
   V xp[4];Cell c{};for(int j=0;j<4;j++){xp[j]=X[p[j]];c.node[j]=p[j];if(physmask&(1<<p[j]))c.mask|=1<<j;}
   Geo g;if(!geometry(xp,g,mode))continue;
   int rows[5]={0,4,8,12,16},cols[16],err=0;for(int j=0;j<16;j++)cols[j]=j%4;
   double dist[27];int light=1;int nq=c.mask?27:4;for(int q=0;q<nq;q++){double N[4],wt;if(c.mask)rule(q,N,wt,mode);else rule_light(q,N,wt);double d=.002;for(int j=0;j<4;j++)d+=N[j]*(.02*X[p[j]][0]+.03*X[p[j]][1]+X[p[j]][2]);dist[q]=d;}
   Request r{};r.ne=1;r.np=4;r.cells=&c;r.points=X;r.u=U;r.k=K;r.nut=nut;r.p={1e-5,1,1,1,1,mode};r.err=&err;
   double result[44]={};for(int scalar=0;scalar<2;scalar++){
    double a[16]={},b[4]={},a2[16]={},b2[4]={};rn::ScalarRequest s{r,T,dist,{4,4,rows,cols,a},b,nullptr,nullptr,scalar,light,nullptr};rn::element(s,0);s.M.val=a2;s.rhs=b2;rn::element_direct(s,0);if(err)return 2;worst=std::max(worst,std::max(rel(a,a2,16),rel(b,b2,4)));std::copy_n(a,16,result+20*scalar);std::copy_n(b,4,result+20*scalar+16);
   }
   double n1[4]={},d1[4]={},n2[4]={},d2[4]={};rn::ScalarRequest s{r,T,dist,{},nullptr,n1,d1,2,light,nullptr};rn::element(s,0);rn::NutRequest np{4,&c,X,U,K,T,dist,nullptr,r.p,light,n2,d2,&err};rn::nut_element(np,0);if(err)return 3;proj=std::max(proj,std::max(rel(n1,n2,4),rel(d1,d2,4)));for(int j=0;j<4;j++)result[40+j]=n1[j]/d1[j];
   if(first){std::copy_n(result,44,ref);first=false;}if(!(mode&5))for(int offset:{0,20,40})permworst=std::max(permworst,rel(result+offset,ref+offset,offset==40?4:20));count++;
  }while(std::next_permutation(p.begin(),p.end()));
 }
 std::cout<<std::setprecision(9)<<"scalar states="<<count<<" baseline/direct="<<worst<<" dedicated nut="<<proj<<" invariant permutation="<<permworst<<"\n";
 return !(count==1536&&worst<1e-8&&proj<1e-8&&permworst<1e-8);
}
