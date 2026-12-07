#pragma once
#include <dlfcn.h>
#include "h470_api.hpp"
// CPU reference remains untouched. H470 only replaces nonlinear volume A,D,C,G terms.
inline void h470_volume(int n,const Cell*cells,const V*points,const double*u,double nu,View A,View D,View C,View G,int*err,const double*nut,int nq,bool split,const double*direct,int mode){
 if(graddiv_projected||!frozen_schur_modes.empty())throw std::runtime_error("H470a supports full grad-div, not projected/frozen modes");
 const int np=C.n; static std::vector<int> offsets;static std::vector<BF2Face> faces;
 if(offsets.empty()){offsets.push_back(0);for(int e=0;e<n;e++){const auto& f=bf2_for(cells[e].node);faces.insert(faces.end(),f.begin(),f.end());offsets.push_back(faces.size());}}
 const char* path=std::getenv("H470_LIB");if(!path)throw std::runtime_error("H470_LIB not set");
 using Fn=int(*)(const H470Request*,char*,int);using Which=int(*)();static void* lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());static Fn fn=reinterpret_cast<Fn>(dlsym(lib,"h470_assemble"));static Which which=reinterpret_cast<Which>(dlsym(lib,"h470_is_cuda"));if(!fn||!which)throw std::runtime_error("H470 backend symbols missing");
 bool cuda=std::string(std::getenv("H470_BACKEND")?std::getenv("H470_BACKEND"):"cuda")=="cuda";if(bool(which())!=cuda)throw std::runtime_error("H470 backend mismatch");
 static int calls=0;int audit=std::getenv("H470_AUDIT_CALLS")?std::stoi(std::getenv("H470_AUDIT_CALLS")):3;bool verify=calls<audit;calls++;
 View views[]={A,D,C,G};std::vector<double> initial[4],result[4];if(verify)for(int i=0;i<4;i++)initial[i].assign(views[i].v,views[i].v+views[i].r[views[i].n]);
 H470Request r{n,np,A.n,nq,int(split),mode,int(nut!=nullptr),int(direct!=nullptr),int(skew_momentum),int(faces.size()),nu,vms_graddiv_scale,graddiv_gamma,bf2_vms_graddiv_scale,bf2_graddiv_gamma,cells,points,offsets.data(),faces.data(),u,nut,direct,A,D,C,G};
 r.tauScale=h483_tau_scale;r.pspgTauScale=h483_pspg_tau_scale;r.mixed=std::getenv("H473_MIXED")!=nullptr;bool cached=std::getenv("H473_CACHE_STATIC")!=nullptr;if(cached){r.bulkGamma=0;r.wallGamma=0;}
 char msg[1024]={};auto t=Clock::now();if(fn(&r,msg,sizeof(msg)))throw std::runtime_error(std::string("H470 backend: ")+msg);double sec=elapsed(t);double rel[4]={};
 if(verify){for(int i=0;i<4;i++){result[i].assign(views[i].v,views[i].v+views[i].r[views[i].n]);std::copy(initial[i].begin(),initial[i].end(),views[i].v);}double g0=graddiv_gamma,g1=bf2_graddiv_gamma;if(cached){graddiv_gamma=0;bf2_graddiv_gamma=0;}if(mode!=2)assembly23_k(n,cells,points,u,nu,A,D,C,err,nut,nq,split,direct);graddiv_gamma=g0;bf2_graddiv_gamma=g1;if(mode!=0)supg_momentum_cpu(n,cells,points,u,nu,A,G,err,nut,nq,split);for(int i=0;i<4;i++){long double dd=0,rr=0;for(size_t j=0;j<result[i].size();j++){double v=views[i].v[j];long double d=result[i][j]-v;dd+=d*d;rr+=(long double)v*v;}rel[i]=sqrt(double(dd/std::max(rr,1e-60L)));std::copy(result[i].begin(),result[i].end(),views[i].v);} }
 std::cout<<"H470_VOLUME backend="<<(cuda?"cuda":"host")<<" call="<<calls<<" mode="<<mode<<" cells="<<n<<" seconds="<<sec<<" audit="<<(verify?"on":"off")<<" A_rel="<<rel[0]<<" D_rel="<<rel[1]<<" C_rel="<<rel[2]<<" G_rel="<<rel[3]<<std::endl;
 if(verify&&(!std::isfinite(rel[0]+rel[1]+rel[2]+rel[3])||std::max({rel[0],rel[1],rel[2],rel[3]})>1e-10))throw std::runtime_error("H470 matrix parity failed");
}
