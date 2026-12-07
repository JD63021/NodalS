#include "solver_tree/source/turbulence/sst_gpu_v2/source/puretet_profile5_eq5_hxt5b/modules/wall/nodal_tangency_host.hpp"
#include <iostream>
#include <iomanip>
int main(){int nv,nf;if(!(std::cin>>nv>>nf))return 1;std::vector<nodal_tangency::Face> f(nf);
 for(auto&w:f)std::cin>>w.ids[0]>>w.ids[1]>>w.ids[2]>>w.n[0]>>w.n[1]>>w.n[2]>>w.area;
 for(bool e:{false,true}){auto r=nodal_tangency::build(nv,f,e);std::cout<<e<<' '<<r.ranks[1]<<' '<<r.ranks[2]<<' '<<r.ranks[3]<<' '<<std::setprecision(17)<<r.idem<<' '<<r.faceError<<' '<<r.maxAngle<<'\n';
 for(auto&p:r.p){for(double a:p.p)std::cout<<a<<' ';std::cout<<'\n';}}
}
