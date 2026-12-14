// Test the exact native state dispatch without full sparse/AMG libraries.
#include <cmath>
#include <iostream>
#include "src_a4_adaptive/tet_assembly.hpp"
using namespace tet;
int main(){
  V x[4]={{{0.,0.,0.}},{{1.,0.,0.}},{{0.,1.,0.}},{{0.,0.,1.}}};
  Work w{}; if(!geometry(x,w.g)||!face_geometry(x,3,w.f[0]))return 1;
  w.nf=1;w.opp[0]=3;for(int i=0;i<4;i++){w.u[i]=10.;w.k[i]=.1;}
  Request r{};r.p={1e-5,1.,1.,1.,1};int err=0;r.err=&err;
  auto a=wallstate(w.g,w.f,w.nf,0,w.u,w.k,r.p),b=a4_wall_state(r,w,0,0);
  if(a.fr!=b.fr||a.beta!=b.beta||a.omega!=b.omega||a.yp!=b.yp||a.beta<=0||err)return 2;
  int idx[4]={-1,-1,-1,0};auto injected=a;injected.omega*=2;injected.fr*=1.25;
  if(rans_a4_adaptive_set(4,idx,1,&injected))return 3;
  b=a4_wall_state(r,w,0,0);if(b.omega!=injected.omega||b.fr!=injected.fr||err)return 4;
  std::cout<<"WALL MODE PASS: native centroid before upload; exact adaptive state after upload\n";
}
