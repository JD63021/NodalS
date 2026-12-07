#pragma once
#include "hex_mesh.hpp"
#include <cstdlib>
#include <iostream>
namespace hx {
// CPU-only dependent face bubble, fixed physical direction per wall face.
struct BF2Face {int axis,sign; V dir; double coeff[24]{};};
inline bool bf2_on=false;
inline std::vector<std::vector<BF2Face>> bf2_faces;
inline std::map<Hex,int> bf2_lookup;
inline constexpr double bf_gp[5]={-.906179845938664,-.538469310105683,0,.538469310105683,.906179845938664};
inline constexpr double bf_gw[5]={.236926885056189,.478628670499366,.568888888888889,.478628670499366,.236926885056189};
inline double bf2_value(int axis,int sign,V r){return .5*(1+sign*r[axis])*(1-r[(axis+1)%3]*r[(axis+1)%3])*(1-r[(axis+2)%3]*r[(axis+2)%3]);}
inline V face_area(const Q&q,int axis,int sign){V v{};for(int d=0;d<3;d++)v[d]=sign*q.det*q.I[axis][d];return v;}
inline void init_bf2(const Mesh&m){bf2_on=std::getenv("WALL_BF2")!=nullptr;if(!bf2_on)return;bf2_faces.assign(m.h.size(),{});bf2_lookup.clear();int count=0;for(auto f:m.f)if(f.tag==3){BF2Face b{};b.axis=f.axis;b.sign=f.sign;V X[8];for(int i=0;i<8;i++)X[i]=m.x[m.h[f.owner][i]];V area{};double moments[24]{},den=0;V bubbleArea{};for(int i=0;i<5;i++)for(int j=0;j<5;j++){V r{};r[b.axis]=b.sign;r[(b.axis+1)%3]=bf_gp[i];r[(b.axis+2)%3]=bf_gp[j];Q q;if(!geometry(X,r,q))throw std::runtime_error("BF2 face geometry");auto n=face_area(q,b.axis,b.sign);double w=bf_gw[i]*bf_gw[j];for(int d=0;d<3;d++){area[d]+=w*n[d];bubbleArea[d]+=w*n[d]*bf2_value(b.axis,b.sign,r);for(int k=0;k<8;k++)moments[8*d+k]+=w*n[d]*q.N[k];}}double len=sqrt(dot(area,area));if(!(len>0))throw std::runtime_error("BF2 degenerate area");for(int d=0;d<3;d++)b.dir[d]=area[d]/len;den=dot(bubbleArea,b.dir);if(!(den>1e-12*len))throw std::runtime_error("BF2 degenerate denominator");for(int k=0;k<24;k++)b.coeff[k]=-moments[k]/den;bf2_faces[f.owner].push_back(b);bf2_lookup[m.h[f.owner]]=f.owner;count++;}std::cout<<"BF2_SETUP faces="<<count<<" cells="<<bf2_lookup.size()<<" independentBubbleDOFs=0\n";}
inline const std::vector<BF2Face>& bf2_for(const int*node){static const std::vector<BF2Face> empty;if(!bf2_on)return empty;Hex h;for(int i=0;i<8;i++)h[i]=node[i];auto it=bf2_lookup.find(h);return it==bf2_lookup.end()?empty:bf2_faces[it->second];}
struct BF2Jet{double val;V grad;double H[3][3]{};};
HX_HD inline BF2Jet bf2_jet(const V X[8],const Q&q,V r,int axis,int sign){
 const int s[8][3]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
 double p[3],dp[3],ddp[3],gr[3],hr[3][3]{},gh[3][3][3]{};for(int a=0;a<3;a++){p[a]=a==axis?.5*(1+sign*r[a]):1-r[a]*r[a];dp[a]=a==axis?.5*sign:-2*r[a];ddp[a]=a==axis?0:-2;}
 BF2Jet b{};b.val=p[0]*p[1]*p[2];for(int a=0;a<3;a++){gr[a]=dp[a]*p[(a+1)%3]*p[(a+2)%3];for(int c=0;c<3;c++)hr[a][c]=a==c?ddp[a]*p[(a+1)%3]*p[(a+2)%3]:dp[a]*dp[c]*p[3-a-c];}
 for(int d=0;d<3;d++)for(int a=0;a<3;a++)b.grad[d]+=gr[a]*q.I[a][d];
 for(int i=0;i<8;i++)for(int a=0;a<3;a++)for(int c=0;c<3;c++)if(a!=c)for(int d=0;d<3;d++)gh[d][a][c]+=X[i][d]*s[i][a]*s[i][c]*(1+s[i][3-a-c]*r[3-a-c])/8.;
 for(int a=0;a<3;a++)for(int c=0;c<3;c++)for(int d=0;d<3;d++)hr[a][c]-=b.grad[d]*gh[d][a][c];
 for(int d=0;d<3;d++)for(int e=0;e<3;e++)for(int a=0;a<3;a++)for(int c=0;c<3;c++)b.H[d][e]+=q.I[a][d]*hr[a][c]*q.I[c][e];return b;
}
struct BF2Basis{V val;double g[3][3]{},H[3][3][3]{},div=0;};
inline void bf2_basis(const V X[8],const Q&q,V r,const std::vector<BF2Face>&faces,BF2Basis*B){for(int i=0;i<24;i++){B[i]=BF2Basis{};int a=i/8,j=i%8;B[i].val[a]=q.N[j];for(int d=0;d<3;d++){B[i].g[a][d]=q.grad[j][d];for(int c=0;c<3;c++)B[i].H[a][d][c]=q.H[j][d][c];}}for(auto&f:faces){auto b=bf2_jet(X,q,r,f.axis,f.sign);for(int i=0;i<24;i++)if(f.coeff[i]!=0)for(int a=0;a<3;a++){double t=f.coeff[i]*f.dir[a];B[i].val[a]+=t*b.val;for(int d=0;d<3;d++){B[i].g[a][d]+=t*b.grad[d];for(int c=0;c<3;c++)B[i].H[a][d][c]+=t*b.H[d][c];}}}for(int i=0;i<24;i++)for(int a=0;a<3;a++)B[i].div+=B[i].g[a][a];}
inline void bf2_correct(const V X[8],const Q&q,V r,const int*nodes,const V U[8],V&wind,double*gu){for(auto&f:bf2_for(nodes)){double alpha=0;for(int i=0;i<24;i++)alpha+=f.coeff[i]*U[i%8][i/8];auto b=bf2_jet(X,q,r,f.axis,f.sign);for(int a=0;a<3;a++){wind[a]+=alpha*f.dir[a]*b.val;if(gu)for(int d=0;d<3;d++)gu[3*a+d]+=alpha*f.dir[a]*b.grad[d];}}}
HX_HD inline double bf2_visc(const BF2Basis&a,const BF2Basis&b){double v=-(2./3)*a.div*b.div;for(int i=0;i<3;i++)for(int j=0;j<3;j++)v+=a.g[i][j]*(b.g[i][j]+b.g[j][i]);return v;}
inline V bf2_traction(const BF2Basis&b,V n){V t{};for(int a=0;a<3;a++){for(int j=0;j<3;j++)t[a]+=(b.g[a][j]+b.g[j][a])*n[j];t[a]-=2./3*b.div*n[a];}return t;}
HX_HD inline V bf2_strong(const BF2Basis&b,V w,double nu,V gn){V t{};for(int a=0;a<3;a++){for(int d=0;d<3;d++)t[a]+=w[d]*b.g[a][d]-nu*(b.H[a][d][d]+b.H[d][a][d]/3.)-gn[d]*(b.g[a][d]+b.g[d][a]);t[a]+=2./3*gn[a]*b.div;}return t;}
}
