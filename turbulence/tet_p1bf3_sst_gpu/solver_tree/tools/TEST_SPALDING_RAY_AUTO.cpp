#include "spalding_ray_integral.hpp"
#include "tet_ray_trace.hpp"
#include "modules/geometry/wall_distance_host.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <map>
using namespace nodals::wall;
using namespace nodals::wall::rayfit;
static double inverse(double yp){double a=0,b=100;for(int i=0;i<100;++i){double m=(a+b)/2;if(spy(m,.4,5.5)<yp)a=m;else b=m;}return (a+b)/2;}
static double oracle(const Node*a,const Data*d,int n,double nu){double l=.1,r=2;for(int i=0;i<120;++i){double x=l+(r-l)/3,y=r-(r-l)/3;if(objective(a,d,n,nu,x)<objective(a,d,n,nu,y))r=y;else l=x;}return (l+r)/2;}
namespace hxt2 {static constexpr int TET_FACE[4][3]={{1,2,3},{0,3,2},{0,1,3},{0,2,1}};}
namespace hxt5b {
struct Point{double x,y,z;};struct Tet{int v[4];};struct HostMesh{std::vector<Point>points;std::vector<Tet>tets;};
struct TetFacePlan{int cell,lf;double area,n[3];};

static constexpr double HL0[12]={
  0.063089014491502,0.063089014491502,0.873821971016996,
  0.249286745170910,0.249286745170910,0.501426509658180,
  0.053145049844816,0.053145049844816,0.310352451033785,
  0.310352451033785,0.636502499121399,0.636502499121399};
static constexpr double HL1[12]={
  0.063089014491502,0.873821971016996,0.063089014491502,
  0.249286745170910,0.501426509658180,0.249286745170910,
  0.310352451033785,0.636502499121399,0.053145049844816,
  0.636502499121399,0.053145049844816,0.310352451033785};
static constexpr double HL2[12]={
  0.873821971016996,0.063089014491502,0.063089014491502,
  0.501426509658180,0.249286745170910,0.249286745170910,
  0.636502499121399,0.310352451033785,0.636502499121399,
  0.053145049844816,0.310352451033785,0.053145049844816};
static constexpr double HW12[12]={
  0.050844906370207,0.050844906370207,0.050844906370207,
  0.116786275726379,0.116786275726379,0.116786275726379,
  0.082851075618374,0.082851075618374,0.082851075618374,
  0.082851075618374,0.082851075618374,0.082851075618374};
#include "tet_wall_ray_integral_cache.inc"
#include "auto_centroid_sampling.inc"
#include "tet_wall_ray_auto_cache.inc"
}

int main(){
 using namespace hxt5b;
 HostMesh m; m.points={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};m.tets={{{0,1,2,3}}};
 std::vector<TetFacePlan> f={{0,3,.5,{0,0,-1}}};
 auto g=auto_face_geometry(m,f,45.);assert(std::abs(g[0].centroidHeight-.25)<1e-14);
 auto start=build_tet_wall_auto_ray_cache(m,f,g,{},1.,30.,300.,4,4096,1e-9);
 assert(start.reportY[0]==-.25 && start.integral.nodes.size()==1);
 auto full=build_tet_wall_auto_ray_cache(m,f,g,{10000.},1.,30.,300.,4,4096,1e-9);
 assert(std::abs(full.reportY[0]-.03)<1e-14 && full.integral.nodes.size()==48);
 auto clipped=build_tet_wall_auto_ray_cache(m,f,g,{1000.},1.,30.,300.,4,4096,1e-9);
 assert(clipped.reportY[0]>.03 && clipped.reportY[0]<.3);
 auto fallback=build_tet_wall_auto_ray_cache(m,f,g,{10.},1.,30.,300.,4,4096,1e-9);
 assert(fallback.reportY[0]==-.25 && fallback.integral.nodes.size()==1);
 for(auto*c:{&start,&full,&clipped,&fallback}){double w=0;for(auto n:c->integral.nodes){w+=n.w;for(auto l:n.l)assert(l>=-8e-9&&l<=1+8e-9);}assert(std::abs(w-1)<1e-10);}
 auto capped=build_tet_wall_auto_ray_cache(m,f,g,{10000.},1.,30.,300.,4,4096,1e-9,2);
 auto uncapped=build_tet_wall_auto_ray_cache(m,f,g,{10000.},1.,30.,300.,4,4096,1e-9,12);
 assert(capped.integral.nodes.size()==24 && uncapped.integral.nodes.size()==48);
 assert(capped.reportY==full.reportY && uncapped.reportY==full.reportY);
 double w=0, cubic=0;for(auto n:capped.integral.nodes){w+=n.w;cubic+=n.w*n.y*n.y*n.y;for(auto l:n.l)assert(l>=-8e-9&&l<=1+8e-9);}
 assert(std::abs(w-1)<1e-10);assert(std::abs(cubic-(std::pow(.03,4)-std::pow(.003,4))/(4*(.03-.003)))<1e-14);
 // Add a chain of tetrahedra using the actual spiral-like split: test a
 // multi-tet ray using a regular triangular prism decomposed into 3 tets per slab.
 HostMesh stack;for(int z=0;z<=8;++z){double h=.01*z;stack.points.push_back({0,0,h});stack.points.push_back({1,0,h});stack.points.push_back({0,1,h});}
 for(int z=0;z<8;++z){int a=3*z,b=a+1,c=a+2,d=a+3,e=a+4,f=a+5;stack.tets.push_back({{a,b,c,f}});stack.tets.push_back({{a,b,e,f}});stack.tets.push_back({{a,d,e,f}});}
 std::vector<TetFacePlan> sf={{0,3,.5,{0,0,-1}}};auto sg=auto_face_geometry(stack,sf,45.);
 auto dense=build_tet_wall_auto_ray_cache(stack,sf,sg,{5000.},1.,30.,300.,4,4096,1e-9,0);
 auto sparse=build_tet_wall_auto_ray_cache(stack,sf,sg,{5000.},1.,30.,300.,4,4096,1e-9,12);
 assert(dense.integral.nodes.size()>144 && sparse.integral.nodes.size()==144 && dense.reportY==sparse.reportY);
 for(auto*c:{&dense,&sparse}){double w=0;std::vector<Data> data;for(auto n:c->integral.nodes){w+=n.w;for(double l:n.l)assert(l>=-8e-9&&l<=1+8e-9);double U=5000.*inverse(n.y*5000.);data.push_back({U,5000.});}assert(std::abs(w-1)<1e-10);double u=0,J=0;assert(fit(c->integral.nodes.data(),data.data(),int(data.size()),1.,u,J));assert(std::abs(u/5000.-1.)<1e-7);}
 auto single=build_tet_wall_auto_ray_cache(stack,sf,sg,{5000.},1.,30.,300.,4,4096,1e-9,12,1);
 assert(single.integral.nodes.size()==12 && single.endpoints.size()==12);
 assert(single.reportY[0]<=sparse.reportY[0]+1e-12 && single.reportY[0]>.006);
 double sw=0;std::vector<Data> sd;
 for(auto n:single.integral.nodes){sw+=n.w;double x=0,y=0,z=0;for(int j=0;j<4;++j){assert(n.l[j]>=-8e-9&&n.l[j]<=1+8e-9);auto p=stack.points[stack.tets[n.cell].v[j]];x+=n.l[j]*p.x;y+=n.l[j]*p.y;z+=n.l[j]*p.z;}assert(std::abs(x-1./3)<1e-12&&std::abs(y-1./3)<1e-12&&std::abs(z-n.y)<1e-12);sd.push_back({5000.*inverse(n.y*5000.),5000.});}
 assert(std::abs(sw-1)<1e-12);double su=0,sJ=0;assert(fit(single.integral.nodes.data(),sd.data(),12,1.,su,sJ)&&std::abs(su/5000.-1)<1e-7);
 auto shortSingle=build_tet_wall_auto_ray_cache(m,f,g,{10000.},1.,30.,300.,4,4096,1e-9,12,1);assert(shortSingle.integral.nodes.size()==12);
 auto clippedSingle=build_tet_wall_auto_ray_cache(m,f,g,{1000.},1.,30.,300.,4,4096,1e-9,12,1);assert(clippedSingle.integral.nodes.size()==12&&clippedSingle.reportY[0]<.3);
 auto fallbackSingle=build_tet_wall_auto_ray_cache(m,f,g,{10.},1.,30.,300.,4,4096,1e-9,12,1);assert(fallbackSingle.integral.nodes.size()==1&&fallbackSingle.reportY[0]==-.25);
 auto initialSingle=build_tet_wall_auto_ray_cache(m,f,g,{},1.,30.,300.,4,4096,1e-9,12,1);assert(initialSingle.integral.nodes.size()==1&&initialSingle.reportY[0]==-.25);
 puts("NODALS_AUTO_RAY_CENTROID_FIT_TEST=PASS");
 puts("NODALS_AUTO_RAY_BUDGET_TEST=PASS");
 puts("NODALS_AUTO_RAY_HOST_TEST=PASS");
}
