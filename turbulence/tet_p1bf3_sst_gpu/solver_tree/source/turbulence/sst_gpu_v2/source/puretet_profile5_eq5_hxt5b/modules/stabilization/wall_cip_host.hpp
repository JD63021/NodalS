#pragma once
#include "../geometry/wall_distance_host.hpp"
#include "wall_cip_metric.hpp"
#include <array>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <map>
#include <limits>
#include <vector>
#include <stdexcept>
namespace nodals_wall_cip {
using namespace nodals::geometry;
constexpr int nd=12;
struct Face {
 int g[nd], trace[4]; // 3 vertices, shared face bubble
 double gram[nd*nd]; // includes area, h^2 and wall orientation; excludes speed/strength
 double orientation;
 DirectionMetric metric; // optional directional length scaling
};
struct Plan { std::vector<Face> faces; std::vector<std::uint64_t> keys; };
inline std::uint64_t key(int a,int b){return (std::uint64_t((std::uint32_t)a)<<32)|std::uint32_t(b);}
template<class Mesh,class Walls> Plan build(const Mesh&M,const Walls&walls){
 if(M.h.nhex||M.h.ninterface||!M.h.ntet||walls.empty())throw std::runtime_error("WCIP requires pure tetrahedra with solid walls");
 auto point=[&](int i)->P3{const auto&p=M.points.at(i);return {p.x,p.y,p.z};};
 std::vector<Triangle> tri; std::vector<P3> normals;std::vector<char> wallnode(M.points.size(),0),near(M.tets.size(),0);
 for(const auto&w:walls){const auto&t=M.tets.at(w.cell);P3 x[3];int j=0;for(int a=0;a<4;++a)if(a!=w.lf){wallnode[t.v[a]]=1;x[j++]=point(t.v[a]);}if(j!=3)throw std::runtime_error("WCIP invalid wall face");tri.push_back(make_triangle(x[0],x[1],x[2]));normals.push_back({w.n[0],w.n[1],w.n[2]});}
 TriangleTree tree(std::move(tri));
 for(size_t c=0;c<M.tets.size();++c)for(int a=0;a<4;++a)near[c]|=wallnode[M.tets[c].v[a]];
 // Global BF3 face DOF is a unique, shared topological face identifier.
 struct Owner{int c=-1,lf=-1;};
 std::vector<Owner> owner(M.h.nvel);std::vector<char> paired(M.h.nvel,0);
 Plan P;
 // Six-point triangle quadrature, degree four exact (weights sum to one).
 const double q[6][3]={{.445948490915965,.445948490915965,.108103018168070},{.445948490915965,.108103018168070,.445948490915965},{.108103018168070,.445948490915965,.445948490915965},{.091576213509771,.091576213509771,.816847572980458},{.091576213509771,.816847572980458,.091576213509771},{.816847572980458,.091576213509771,.091576213509771}};
 const double w[6]={.223381589678011,.223381589678011,.223381589678011,.109951743655322,.109951743655322,.109951743655322};
 for(int c=0;c<(int)M.tets.size();++c)for(int lf=0;lf<4;++lf){
   int b=M.tetVel[c].g[4+lf];if(b<(int)M.h.nv||b>=(int)M.h.nvel)throw std::runtime_error("WCIP invalid face DOF");
   auto &o=owner[b];if(o.c<0){o={c,lf};continue;}if(paired[b])throw std::runtime_error("WCIP nonmanifold face");paired[b]=1;
   if(!near[c]&&!near[o.c])continue;
   Face f{};int n=0;for(int side=0;side<2;++side)for(int a=0;a<8;++a){const int cell=(side==0 ? o.c : c);int g=M.tetVel[cell].g[a];if(std::find(f.g,f.g+n,g)==f.g+n){if(n>=nd)throw std::runtime_error("WCIP invalid union");f.g[n++]=g;}}
   if(n!=nd)throw std::runtime_error("WCIP face union must contain 12 DOFs");
   int v[3],k=0;for(int a=0;a<4;++a)if(a!=lf)v[k++]=M.tets[c].v[a];std::sort(v,v+3);
   for(int a=0;a<3;++a)f.trace[a]=v[a];f.trace[3]=b;
   P3 x[3]={point(v[0]),point(v[1]),point(v[2])};auto crossF=cross(sub(x[1],x[0]),sub(x[2],x[0]));double area=.5*std::sqrt(dot(crossF,crossF));if(!(area>0))throw std::runtime_error("WCIP zero face area");auto nf=mul(crossF,.5/area);
   auto mid=mul(add(add(x[0],x[1]),x[2]),1./3.);auto nearest=tree.nearest(mid);if(nearest.second<0)throw std::runtime_error("WCIP wall query failed");auto nw=normals.at(nearest.second);double d=dot(nf,nw);f.orientation=std::max(0.,std::min(1.,1.-d*d));
   double ha=3*M.tetGeom[o.c].volume/area,hb=3*M.tetGeom[c].volume/area,h=2*ha*hb/(ha+hb);if(!(h>0))throw std::runtime_error("WCIP invalid height");
   // Physical barycentric gradients give a permutation-invariant metric.
   f.metric.h2=h*h;f.metric.orientation=f.orientation;
   for(int j=0;j<3;++j){f.metric.nf[j]=nf[j];f.metric.nw[j]=nw[j];}
   for(int side=0;side<2;++side){const int cell=side?c:o.c;const auto&I=M.tetGeom[cell].invJ;
     for(int j=0;j<3;++j){double s=0.;for(int k=0;k<3;++k){double x=I[3*k+j];f.metric.grad[side][k+1][j]=x;s+=x;}f.metric.grad[side][0][j]=-s;}
   }
   for(int qi=0;qi<6;++qi){double jump[nd]={};for(int side=0;side<2;++side){int cell=side?c:o.c;std::array<double,4> l{};
     for(int j=0;j<3;++j){const auto&t=M.tets[cell];auto at=std::find(t.v,t.v+4,v[j]);if(at==t.v+4)throw std::runtime_error("WCIP face owner mismatch");l[at-t.v]=q[qi][j];}
     double gr[8][3];hxt2::tet_grad_ref_host(l,gr);const auto&I=M.tetGeom[cell].invJ;
     for(int a=0;a<8;++a){int p=int(std::find(f.g,f.g+nd,M.tetVel[cell].g[a])-f.g);double val=0;for(int j=0;j<3;++j)val+=nf[j]*(gr[a][0]*I[j]+gr[a][1]*I[3+j]+gr[a][2]*I[6+j]);jump[p]+=(side?-val:val);}
   }
   double fac=area*h*h*f.orientation*w[qi];for(int a=0;a<nd;++a)for(int j=0;j<nd;++j)f.gram[a*nd+j]+=fac*jump[a]*jump[j];}
   for(int a=0;a<nd;++a)for(int j=0;j<nd;++j){if(!std::isfinite(f.gram[a*nd+j]))throw std::runtime_error("WCIP nonfinite Gram");P.keys.push_back(key(f.g[a],f.g[j]));}
   P.faces.push_back(f);
 }
 if(P.faces.empty())throw std::runtime_error("WCIP no eligible interior faces");
 return P;
}
template<class CSR> std::vector<int> slots(const Plan&P,const CSR&A){
 if(A.col.size()>=(size_t)std::numeric_limits<int>::max())throw std::runtime_error("WCIP CSR slot overflow");
 std::vector<int>s; s.reserve(P.faces.size()*nd*nd);
 for(const auto&f:P.faces)for(int a:f.g)for(int b:f.g){auto lo=A.row[a],hi=A.row[a+1];auto it=std::lower_bound(A.col.begin()+lo,A.col.begin()+hi,b);if(it==A.col.begin()+hi||*it!=b)throw std::runtime_error("WCIP missing CSR slot");s.push_back(int(it-A.col.begin()));}return s;
}
}
