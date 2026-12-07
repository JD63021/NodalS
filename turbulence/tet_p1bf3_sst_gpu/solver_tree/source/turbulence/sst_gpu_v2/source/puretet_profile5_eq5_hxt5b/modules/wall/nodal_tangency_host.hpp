#pragma once
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
namespace nodal_tangency {
using V=std::array<double,3>;
struct Projector { double p[9]; double n[3]; int rank; }; // rank of removed directions; 0 means identity
struct Face {std::array<int,3> ids; V n; double area;};
struct Result {std::vector<Projector> p; int ranks[4]={}; double maxAngle=0.,minRatio=1.,idem=0.,faceError=0.;};
inline double dot(const V&a,const V&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline double norm(const V&a){return std::sqrt(dot(a,a));}
inline Result build(int nv,const std::vector<Face>&faces,bool exact,double tol=1e-10){
 if(nv<=0||!(tol>0&&tol<1e-3))throw std::runtime_error("nodal tangency: invalid size/tolerance");
 Result out;out.p.resize(nv);std::vector<V>sum(nv);std::vector<double>area(nv);std::vector<std::vector<V>> normals(nv);
 for(const auto&f:faces){if(!(f.area>0.)||std::abs(norm(f.n)-1.)>1e-10)throw std::runtime_error("nodal tangency: invalid face geometry");
  for(int i:f.ids){if(i<0||i>=nv)throw std::runtime_error("nodal tangency: invalid vertex ID");area[i]+=f.area;normals[i].push_back(f.n);for(int d=0;d<3;++d)sum[i][d]+=f.area*f.n[d];}}
 for(int i=0;i<nv;++i){auto &p=out.p[i];p={};for(int d=0;d<3;++d)p.p[3*d+d]=1.;if(area[i]==0.)continue;
  const double len=norm(sum[i]),ratio=len/area[i];out.minRatio=std::min(out.minRatio,ratio);
  if(!(ratio>1e-10))throw std::runtime_error("nodal tangency: cancelling wall normals; inspect geometry");
  V avg{};for(int d=0;d<3;++d)p.n[d]=avg[d]=sum[i][d]/len;
  V basis[3]={};int rank=0;
  // Pivoted, twice-reorthogonalized normal-space construction. No geometric axis assumed.
  while(rank<3){double best=0.;V bestv{};for(auto v:normals[i]){
    for(int pass=0;pass<2;++pass)for(int j=0;j<rank;++j){double a=dot(v,basis[j]);for(int d=0;d<3;++d)v[d]-=a*basis[j][d];}
    double l=norm(v);if(l>best){best=l;bestv=v;}}
   if(best<=tol)break;for(int d=0;d<3;++d)basis[rank][d]=bestv[d]/best;++rank;
  }
  ++out.ranks[rank];p.rank=exact?rank:1;
  if(!exact)basis[0]=avg;
  for(int a=0;a<3;++a)for(int b=0;b<3;++b){for(int j=0;j<p.rank;++j)p.p[3*a+b]-=basis[j][a]*basis[j][b];if(p.rank==3)p.p[3*a+b]=0.;}
  for(int a=0;a<3;++a)for(int b=0;b<3;++b){double v=-p.p[3*a+b];for(int k=0;k<3;++k)v+=p.p[3*a+k]*p.p[3*k+b];out.idem=std::max(out.idem,std::abs(v));}
  for(const auto&n:normals[i]){out.maxAngle=std::max(out.maxAngle,std::acos(std::max(-1.,std::min(1.,dot(avg,n))))*180./std::acos(-1.));
   V v{};for(int a=0;a<3;++a)for(int b=0;b<3;++b)v[a]+=p.p[3*a+b]*n[b];out.faceError=std::max(out.faceError,norm(v));}
 }
 if(out.idem>1e-12||(exact&&out.faceError>10*tol))throw std::runtime_error("nodal tangency: projector audit failed");return out;
}
} // namespace nodal_tangency
