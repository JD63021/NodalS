#include "tet_element.hpp"
#include <algorithm>
#include <vector>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <omp.h>
#include <chrono>
using tet::V; using tet::dot; using tet::sub; using tet::cross;
static V add(V a,V b){return {{a[0]+b[0],a[1]+b[1],a[2]+b[2]}};}
static V mul(V a,double t){return {{a[0]*t,a[1]*t,a[2]*t}};}
static double d2(V a,V b){auto d=sub(a,b);return dot(d,d);}
static double segment(V p,V a,V b){auto v=sub(b,a);double den=dot(v,v);return d2(p,add(a,mul(v,den>0?std::clamp(dot(sub(p,a),v)/den,0.,1.):0.)));}
static double triangle(V p,V a,V b,V c){V ab=sub(b,a),ac=sub(c,a),n=cross(ab,ac);double nn=dot(n,n);if(nn>0){double h=dot(sub(p,a),n);V q=sub(p,mul(n,h/nn)),v=sub(q,a);double x=dot(ab,ab),y=dot(ab,ac),z=dot(ac,ac),r=dot(v,ab),s=dot(v,ac);double u=(z*r-y*s)/nn,w=(x*s-y*r)/nn;if(u>=0&&w>=0&&u+w<=1)return h*h/nn;}return std::min({segment(p,a,b),segment(p,b,c),segment(p,c,a)});}
struct Tri{V a,b,c,mid;};
struct Node{V lo,hi;int begin,end,left=-1,right=-1;};
struct Tree{std::vector<Tri> f;std::vector<Node> nodes;int build(int a,int b){Node t{};t.begin=a;t.end=b;for(int j=0;j<3;j++){t.lo[j]=INFINITY;t.hi[j]=-INFINITY;for(int i=a;i<b;i++){t.lo[j]=std::min({t.lo[j],f[i].a[j],f[i].b[j],f[i].c[j]});t.hi[j]=std::max({t.hi[j],f[i].a[j],f[i].b[j],f[i].c[j]});}}int id=nodes.size();nodes.push_back(t);if(b-a>8){int d=0;for(int j=1;j<3;j++)if(t.hi[j]-t.lo[j]>t.hi[d]-t.lo[d])d=j;int m=(a+b)/2;std::nth_element(f.begin()+a,f.begin()+m,f.begin()+b,[d](const Tri&x,const Tri&y){return x.mid[d]<y.mid[d];});int l=build(a,m),r=build(m,b);nodes[id].left=l;nodes[id].right=r;}return id;}
 double box(int i,V p)const{const auto& n=nodes[i];double s=0;for(int j=0;j<3;j++){double v=std::max({0.,n.lo[j]-p[j],p[j]-n.hi[j]});s+=v*v;}return s;}
 void query(int i,V p,double& best)const{if(box(i,p)>best)return;auto&n=nodes[i];if(n.left<0){for(int j=n.begin;j<n.end;j++)best=std::min(best,triangle(p,f[j].a,f[j].b,f[j].c));return;}int l=n.left,r=n.right;if(box(l,p)>box(r,p))std::swap(l,r);query(l,p,best);query(r,p,best);}
};
static int distances(const V*x,int ne,const int*e,int nf,const int*faces,double*out,const int*mask,int light,int mode=0){try{if(nf<=0)return 1;Tree t;for(int i=0;i<nf;i++){V a=x[faces[3*i]],b=x[faces[3*i+1]],c=x[faces[3*i+2]];t.f.push_back({a,b,c,mul(add(add(a,b),c),1./3)});}t.build(0,nf);for(int i=0;i<ne;i++)for(int q=0;q<(light&&!mask[i]?4:27);q++){double N[4],w;if(light&&!mask[i])tet::rule_light(q,N,w);else tet::rule(q,N,w,mode);V p{};for(int j=0;j<4;j++)p=add(p,mul(x[e[4*i+j]],N[j]));double best=INFINITY;t.query(0,p,best);out[27*i+q]=sqrt(best);if(!std::isfinite(best)||best<=0)return 2;}return 0;}catch(...){return 3;}}

extern "C" int wall_distances(const V*x,int ne,const int*e,int nf,const int*f,double*out){return distances(x,ne,e,nf,f,out,nullptr,0);}
extern "C" int wall_distances_light(const V*x,int ne,const int*e,int nf,const int*f,double*out,const int*mask,int light){return distances(x,ne,e,nf,f,out,mask,light);}

// Same exact triangle/BVH distance, with read-only shared tree and disjoint output rows.
// offsets == nullptr retains the legacy 27-wide layout, even for light quadrature.
extern "C" int wall_distances_parallel_mode(const V*x,int ne,const int*e,int nf,const int*faces,double*out,const int*mask,int light,const int*offsets,int threads,double*timing,int*actual,int mode){
 try {
  if(nf<=0||ne<=0||threads<1||(light&&!mask))return 1;
  if(offsets){if(offsets[0]!=0)return 4;for(int i=0;i<ne;i++)if(offsets[i+1]-offsets[i]!=(light&&!mask[i]?4:27))return 4;}
  using Clock=std::chrono::steady_clock;auto start=Clock::now();Tree t;t.f.reserve(nf);
  for(int i=0;i<nf;i++){V a=x[faces[3*i]],b=x[faces[3*i+1]],c=x[faces[3*i+2]];t.f.push_back({a,b,c,mul(add(add(a,b),c),1./3)});}t.build(0,nf);
  auto built=Clock::now();int bad=0;omp_set_dynamic(0);
  #pragma omp parallel num_threads(threads) reduction(|:bad)
  {
   #pragma omp single
   *actual=omp_get_num_threads();
   #pragma omp for schedule(dynamic,128)
   for(int i=0;i<ne;i++){
    bool low=light&&!mask[i];int base=offsets?offsets[i]:27*i;
    for(int q=0;q<(low?4:27);q++){double N[4],w;if(low)tet::rule_light(q,N,w);else tet::rule(q,N,w,mode);V p{};for(int j=0;j<4;j++)p=add(p,mul(x[e[4*i+j]],N[j]));double best=INFINITY;t.query(0,p,best);out[base+q]=sqrt(best);if(!std::isfinite(best)||best<=0)bad=1;}
   }
  }
  timing[0]=std::chrono::duration<double>(built-start).count();timing[1]=std::chrono::duration<double>(Clock::now()-built).count();return bad?2:0;
 }catch(...){return 3;}
}

extern "C" int wall_distances_light_mode(const V*x,int ne,const int*e,int nf,const int*f,double*out,const int*mask,int light,int mode){return distances(x,ne,e,nf,f,out,mask,light,mode);}
extern "C" int wall_distances_parallel(const V*x,int ne,const int*e,int nf,const int*f,double*out,const int*mask,int light,const int*offsets,int threads,double*timing,int*actual){return wall_distances_parallel_mode(x,ne,e,nf,f,out,mask,light,offsets,threads,timing,actual,0);}
