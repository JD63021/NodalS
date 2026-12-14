#ifdef SMP_PMIS
#include "pmis_adapter.hpp"
#endif
#include "simple_native.hpp"
extern "C" int simple_solve(const smp::Desc*m,const smp::LevelDesc*l,int nl,const int*off,int nc,const int*ids,const double*diag,const double*inv,const double*f,const double*g,double*u,double*p,smp::Params par,smp::Result*out,int*done,char*msg,int cap){try{smp::solve(m,l,nl,off,nc,ids,diag,inv,f,g,u,p,par,out,done);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int simple_is_cuda(){
#ifdef __CUDACC__
return 1;
#else
return 0;
#endif
}

extern "C" void simple_profile(double*out){out[0]=smp::setup_seconds;out[1]=smp::solve_seconds;out[2]=double(smp::peak_bytes);}

#include "block_schur.hpp"
extern "C" int simple_block_schur(smp::Desc b,const double*xyz,const double*h,int nf,smp::Desc c,const int*er,double*out,char*msg,int cap){try{smp::block_schur(b,xyz,h,nf,c,er,out);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" double simple_schur_peak(){return smp::schur_peak;}

extern "C" int simple_pmis_available(){
#ifdef SMP_PMIS
return 1;
#else
return 0;
#endif
}
extern "C" void simple_pmis_config(int smoother,double theta,int pmax,int terminal,double omega,int sweeps,int interval,int fine){
#ifdef SMP_PMIS
smp::pmis_smoother=smoother;smp::pmis_theta=theta;smp::pmis_pmax=pmax;smp::pmis_terminal=terminal;smp::pmis_omega=omega;smp::pmis_sweeps=sweeps;smp::pmis_interval=interval;smp::pmis_refresh_fine=fine;
#endif
}
extern "C" int simple_pmis_profile(double*out,int*levels,int cap){
#ifdef SMP_PMIS
out[0]=smp::pmis_build_s;out[1]=smp::pmis_refresh_s;out[2]=double(smp::pmis_bytes());if(!smp::pmis_session)return 0;int n=std::min(cap,(int)smp::pmis_session->level_sizes.size());std::copy_n(smp::pmis_session->level_sizes.begin(),n,levels);return n;
#else
out[0]=out[1]=out[2]=0;return 0;
#endif
}
extern "C" void simple_pmis_reset(){
#ifdef SMP_PMIS
smp::pmis_session.reset();
#endif
}
extern "C" void simple_pmis_complexity(double*out){out[0]=out[1]=0;
#ifdef SMP_PMIS
if(smp::pmis_session){auto&m=*smp::pmis_session->mg;double nz=m.fine.val.n,n=m.fine.n;out[0]=nz;out[1]=n;for(auto&l:m.L){out[0]+=l->val.n;out[1]+=l->n;}out[0]/=nz;out[1]/=n;}
#endif
}

#include "nodal_blocks.hpp"
extern "C" int simple_nodal_inverse(int n,const double* h,double* out,double* stats,char* msg,int cap){try{smp::nodal_inverse_bridge(n,h,out,stats);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

#include "g4b_ops.hpp"
extern "C" int simple_g4b_reduce(smp::Desc a,int nr,const int*rows,const int*map,const int*rp,const double*bc,double*out,double*action,double*stats,char*msg,int cap){try{g4b::reduce_bridge(a,nr,rows,map,rp,bc,out,action,stats);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

#include "g4c_schur.hpp"
extern "C" int simple_g4c_solve(const smp::Desc*m,const smp::LevelDesc*l,int nl,const int*off,int nc,const int*ids,const double*diag,const double*H,const double*f,const double*g,double*u,double*p,smp::Params par,smp::Result*out,int*done,const double*refS,const double*refInv,const int*cs,int ncs,const int*er,char*msg,int cap){try{smp::SchurInput in{H,refS,refInv,cs,ncs,er,smp::g4c_prepare};smp::solve(m,l,nl,off,nc,ids,diag,nullptr,f,g,u,p,par,out,done,&in);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" void simple_g4c_profile(double*out){std::copy_n(smp::g4c_profile,8,out);}

extern "C" int simple_g4c2_solve(const smp::Desc*m,const smp::LevelDesc*l,int nl,const int*off,int nc,const int*ids,const double*diag,const double*H,const double*f,const double*g,double*u,double*p,smp::Params par,smp::Result*out,int*done,const double*refS,const double*refInv,const int*cs,int ncs,const int*er,const smp::DeviceFlow*dev,char*msg,int cap){try{if(!dev||dev->nv!=m[0].n||dev->np!=m[4].n||dev->az!=m[0].nnz||dev->dz!=m[2].nnz||dev->gz!=m[3].nnz||dev->cz!=m[4].nnz)throw std::runtime_error("G4C2 missing or mismatched device handoff");
#ifdef __CUDACC__
int device;ck(cudaGetDevice(&device));if(device!=dev->device)throw std::runtime_error("G4C2 device changed during handoff");
#endif
smp::SchurInput in{nullptr,refS,refInv,cs,ncs,er,smp::g4c_prepare};smp::solve(m,l,nl,off,nc,ids,diag,nullptr,f,g,u,p,par,out,done,&in,dev);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
