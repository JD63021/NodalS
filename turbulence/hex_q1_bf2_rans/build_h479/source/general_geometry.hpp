#pragma once
namespace hx {
inline V subg(V a,V b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
inline V crossg(V a,V b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
inline V axg(V a,V b,double t){for(int d=0;d<3;d++)a[d]+=t*b[d];return a;}
inline V general_inlet(const Mesh&m){V a{};for(auto f:m.f)if(f.tag==1){V X[8];for(int i=0;i<8;i++)X[i]=m.x[m.h[f.owner][i]];for(int i=0;i<3;i++)for(int j=0;j<3;j++){V r{};r[f.axis]=f.sign;r[(f.axis+1)%3]=gp[i];r[(f.axis+2)%3]=gp[j];Q q;if(!geometry(X,r,q))throw std::runtime_error("bad inlet geometry");a=axg(a,face_area(q,f.axis,f.sign),gw[i]*gw[j]);}}double l=sqrt(dot(a,a));if(!(l>0))throw std::runtime_error("no valid inlet");for(int d=0;d<3;d++)a[d]/=-l;return a;}
struct DistTri {V a,b,c,n,ab,bc,ca;double n2;};
inline DistTri tri(V a,V b,V c){V ab=subg(b,a),bc=subg(c,b),ca=subg(a,c),n=crossg(ab,subg(c,a));double n2=dot(n,n);if(!(n2>0))throw std::runtime_error("degenerate wall triangle");return {a,b,c,n,ab,bc,ca,n2};}
inline double segdist(V p,V a,V ab){V r=subg(p,a);double t=std::max(0.,std::min(1.,dot(r,ab)/dot(ab,ab)));r=axg(r,ab,-t);return dot(r,r);}
inline double tridist(V p,const DistTri&t){V ap=subg(p,t.a);double h=dot(ap,t.n);if(dot(crossg(t.ab,ap),t.n)>=0&&dot(crossg(t.bc,subg(p,t.b)),t.n)>=0&&dot(crossg(t.ca,subg(p,t.c)),t.n)>=0)return h*h/t.n2;return std::min({segdist(p,t.a,t.ab),segdist(p,t.b,t.bc),segdist(p,t.c,t.ca)});}
inline std::map<Hex,std::vector<double>> distance_cache;
inline int distance_order=0;
inline std::map<Hex,std::vector<double>> h473_dist2;
inline void init_wall_distance(const Mesh&m,int order){std::vector<DistTri> ts;for(auto f:m.f)if(f.tag==3){int faceidx[6][4]={{0,3,7,4},{1,2,6,5},{0,1,5,4},{3,2,6,7},{0,1,2,3},{4,5,6,7}};V x[4];for(int i=0;i<4;i++)x[i]=m.x[m.h[f.owner][faceidx[2*f.axis+(f.sign>0)][i]]];auto t=tri(x[0],x[1],x[2]);double h=fabs(dot(subg(x[3],x[0]),t.n))/sqrt(t.n2);if(h>1e-10*std::max(1.,sqrt(dot(t.ab,t.ab))))throw std::runtime_error("general geometry currently requires planar wall quads");ts.push_back(t);ts.push_back(tri(x[0],x[2],x[3]));}if(ts.empty())throw std::runtime_error("no wall triangles");distance_order=order;double mn=1e100,mx=0;for(auto h:m.h){V X[8];for(int i=0;i<8;i++)X[i]=m.x[h[i]];auto& ds=distance_cache[h];for(int a=0;a<order;a++)for(int b=0;b<order;b++)for(int c=0;c<order;c++){Q q;if(!geometry(X,{{qp23(order,a),qp23(order,b),qp23(order,c)}},q))throw std::runtime_error("distance bad Jacobian");double d=1e100;for(auto&t:ts)d=std::min(d,tridist(q.x,t));d=sqrt(d);mn=std::min(mn,d);mx=std::max(mx,d);ds.push_back(d);}if(std::getenv("H473_MIXED")&&bf2_for(h.data()).empty()){auto& d2=h473_dist2[h];for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){Q q;if(!geometry(X,{{qp23(2,a),qp23(2,b),qp23(2,c)}},q))throw std::runtime_error("H473 distance bad Jacobian");double d=1e100;for(auto&t:ts)d=std::min(d,tridist(q.x,t));d2.push_back(sqrt(d));}}}std::cout<<"H453_WALL_DISTANCE nearest_planar_quad cached_cells="<<distance_cache.size()<<" triangles="<<ts.size()<<" min="<<mn<<" max="<<mx<<std::endl;}
inline double h473_wall_distance(const int*node,int t){Hex h;std::copy(node,node+8,h.begin());return h473_dist2.at(h).at(t);}
inline double wall_distance_at(const int*node,int order,int t){if(distance_cache.empty()||order!=distance_order)return -1.;Hex h;std::copy(node,node+8,h.begin());return distance_cache.at(h).at(t);}
}
