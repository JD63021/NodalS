#pragma once
#include "mapped_p1.hpp"
#include <vector>
#include <array>
#include <algorithm>
#include <stdexcept>
namespace nodals_mapped {
struct Q {double l[4],w;};
struct Rule1 {std::vector<double>x,w;};
inline Rule1 gauss(int n){Rule1 q; q.x.resize(n);q.w.resize(n);for(int i=0;i<(n+1)/2;++i){double z=std::cos(3.14159265358979323846*(i+.75)/(n+.5)),p=0,dp=0;for(int it=0;it<80;++it){double p0=1,p1=z;for(int j=2;j<=n;++j){double v=((2*j-1)*z*p1-(j-1)*p0)/j;p0=p1;p1=v;}p=p1;dp=n*(z*p1-p0)/(z*z-1);double nz=z-p/dp;if(std::abs(nz-z)<1e-15){z=nz;break;}z=nz;}double w=1/((1-z*z)*dp*dp);q.x[i]=(1-z)/2;q.x[n-1-i]=(1+z)/2;q.w[i]=q.w[n-1-i]=w;}return q;}
// Duffy rule inside each barycentric group; split only the wall-normal t.
// Integrates reference simplex of measure 1/(d-1)! for d vertices.
struct Group{std::array<double,3> l;double w;};
inline std::vector<Group> group(int n,const Rule1&q){std::vector<Group>r;if(n==1){r.push_back({{1,0,0},1});return r;}for(size_t i=0;i<q.x.size();++i){double x=q.x[i];if(n==2){r.push_back({{1-x,x,0},q.w[i]});continue;}for(size_t j=0;j<q.x.size();++j){double y=q.x[j];r.push_back({{(1-x)*(1-y),x,(1-x)*y},q.w[i]*q.w[j]*(1-x)});}}return r;}
inline std::vector<Q> quadrature(unsigned mask,Config m,int normalOrder=8,int transverseOrder=5,int omitted=-1){
 int I[4],W[4],ni=0,nw=0;for(int a=0;a<4;++a)if(a!=omitted){if(mask&(1u<<a))I[ni++]=a;else W[nw++]=a;}
 Rule1 q=gauss(normalOrder),g=gauss(transverseOrder);std::vector<Q> r;
 if(!ni||!nw){int ids[4],n=0;for(int a=0;a<4;++a)if(a!=omitted)ids[n++]=a;if(n==3){for(auto a:group(3,g)){Q z{};for(int j=0;j<3;++j)z.l[ids[j]]=a.l[j];z.w=a.w;r.push_back(z);}}else{for(size_t k=0;k<q.x.size();++k)for(auto a:group(3,g)){Q z{};double t=q.x[k];z.l[ids[0]]=t;for(int j=0;j<3;++j)z.l[ids[j+1]]=(1-t)*a.l[j];z.w=q.w[k]*(1-t)*(1-t)*a.w;r.push_back(z);}}return r;}
 std::vector<double>cuts={0,1};if(m.theta!=0&&m.hp>0)for(double y:{1.,5.,10.,20.,30.,60.,100.,200.,300.,600.})if(y<m.hp)cuts.push_back(y/m.hp);std::sort(cuts.begin(),cuts.end());auto in=group(ni,g),wa=group(nw,g);
 for(size_t k=1;k<cuts.size();++k)for(size_t i=0;i<q.x.size();++i){double dt=cuts[k]-cuts[k-1],t=cuts[k-1]+dt*q.x[i],wt=dt*q.w[i]*std::pow(t,ni-1)*std::pow(1-t,nw-1);for(auto a:in)for(auto b:wa){Q z{};for(int j=0;j<ni;++j)z.l[I[j]]=t*a.l[j];for(int j=0;j<nw;++j)z.l[W[j]]=(1-t)*b.l[j];z.w=wt*a.w*b.w;r.push_back(z);}}
 return r;
}
struct Tables {
 // d[component basis kind][a][reference direction] = int grad phi
 // stiffness[test kind][trial kind][a][b][j][k] = int grad phi_a,j grad phi_b,k
 // convection[test kind][carrier kind][trial kind][a][m][b][j]
 // kind 0=ordinary, kind 1=mapped axial; scalar k/omega use first four of kind 0.
 double d[2][8][3]={};double stiffness[2][2][8][8][3][3]={};double convection[2][2][2][8][8][8][3]={};double mass[2][2][8][8]={};double mean[2][8]={};
 double face[4][2][8]={};
};
inline Tables build(unsigned mask,Config m,int no=8,int to=5){Tables T{};for(const auto&q:quadrature(mask,m,no,to)){double p[2][8],g[2][8][3];basis(q.l,mask,m,1,p[0],g[0]);basis(q.l,mask,m,0,p[1],g[1]);for(int a=0;a<8;++a)for(int i=0;i<2;++i){T.mean[i][a]+=q.w*p[i][a];for(int j=0;j<3;++j)T.d[i][a][j]+=q.w*g[i][a][j];for(int b=0;b<8;++b)for(int k=0;k<2;++k){T.mass[i][k][a][b]+=q.w*p[i][a]*p[k][b];for(int j=0;j<3;++j)for(int h=0;h<3;++h)T.stiffness[i][k][a][b][j][h]+=q.w*g[i][a][j]*g[k][b][h];for(int c=0;c<8;++c)for(int v=0;v<2;++v)for(int j=0;j<3;++j)T.convection[i][v][k][a][c][b][j]+=q.w*p[i][a]*p[v][c]*g[k][b][j];}}}
 for(int f=0;f<4;++f)for(const auto&q:quadrature(mask,m,no,to,f)){double p[8],g[8][3];for(int i=0;i<2;++i){basis(q.l,mask,m,i?0:1,p,g);for(int a=0;a<8;++a)T.face[f][i][a]+=2*q.w*p[a];}}return T;}
// Actual physical 3D local velocity matrix, including full vector advection
// and optional deviatoric part, and P0 divergence row. Frozen constant nuEff.
inline void local(const Tables&T,const double I[9],double det,double nuEff,const double U[3][8],bool deviatoric,double A[24][24],double B[24]){
 for(int i=0;i<3;++i)for(int a=0;a<8;++a){int ia=8*i+a,k=i==0;B[ia]=0;for(int j=0;j<3;++j)B[ia]+=det*T.d[k][a][j]*I[3*j+i];for(int c=0;c<3;++c)for(int b=0;b<8;++b){int cb=8*c+b,h=c==0;double v=0;for(int r=0;r<3;++r)for(int s=0;s<3;++s){double q=T.stiffness[k][h][a][b][r][s];if(i==c)for(int d=0;d<3;++d)v+=nuEff*q*I[3*r+d]*I[3*s+d];if(deviatoric)v+=nuEff*q*(I[3*r+c]*I[3*s+i]-(2./3)*I[3*r+i]*I[3*s+c]);}if(i==c)for(int j=0;j<3;++j)for(int d=0;d<3;++d)for(int m=0;m<8;++m)v+=U[d][m]*I[3*j+d]*T.convection[k][d==0][h][a][m][b][j];A[ia][cb]=det*v;}}
}
inline void scalar_convection(const Tables&T,const double I[9],double det,const double U[3][8],double C[4][4]){for(int a=0;a<4;++a)for(int b=0;b<4;++b){double v=0;for(int j=0;j<3;++j)for(int d=0;d<3;++d)for(int m=0;m<8;++m)v+=U[d][m]*I[3*j+d]*T.convection[0][d==0][0][a][m][b][j];C[a][b]=det*v;}}
}
