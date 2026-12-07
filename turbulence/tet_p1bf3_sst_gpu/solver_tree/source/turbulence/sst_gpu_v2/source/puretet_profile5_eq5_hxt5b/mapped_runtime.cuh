#pragma once
#include "mapped_reference.hpp"
#include "mapped_nut_core.hpp" // NODALS_MAPPED_NUT_V1
#include "mapped_nut_gradient.hpp"
#include "mapped_omega.hpp"
#include "mapped_omega_point.hpp"
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>
namespace nodals_mapped {
// One globally frozen profile shape across the first layer guarantees C0
// compatibility. No physical coordinate or existing DOF numbering changes.
struct NativeQ { double l[4],w,p[2][8],g[2][8][3]; };
static Config hostConfig{};
// NODALS_F2_ROBIN_T2_V1: diagnostic override ONLY for the wall closure.
static int hostRobinT2=0;
__device__ __constant__ int deviceRobinT2=0;
static double hostNutChi=0.; static int hostNutGeo=0,hostNutAuditEvery=25;
__device__ __constant__ double deviceNutChi=0.;
__device__ __constant__ int deviceNutGeo=0;
static int hostNutShape=0;
static double hostOmegaBlend=0.;
__device__ __constant__ double deviceOmegaBlend=0.;
__device__ __constant__ int deviceNutShape=0;
static std::vector<unsigned char> hostMask;
static std::vector<NativeQ> hostQ;
static int hostOffset[16*5+1]={};
__device__ __constant__ Config deviceConfig;
__device__ __constant__ const unsigned char* deviceMasks=nullptr;
__device__ __constant__ const NativeQ* deviceQ=nullptr;
__device__ __constant__ int deviceOffset[16*5+1];
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(std::string("mapped runtime: ")+cudaGetErrorString(e));}
struct NativeStorage{
 unsigned char* mask=nullptr; NativeQ* q=nullptr;
 ~NativeStorage(){if(mask)cudaFree(mask);if(q)cudaFree(q);}
 template<class Mesh> void init(const Mesh&M){
  const char* x=std::getenv("NODALS_MAPPED_THETA");double th=x?std::stod(x):0.;if(!std::isfinite(th)||th<0||th>1)throw std::runtime_error("mapped theta outside [0,1]");
  const char* mode=std::getenv("NODALS_MAPPED_VELOCITY_MODE");
  std::string basisMode=mode?mode:"p1_map";
  const bool rb=basisMode=="residual_bf3";
  if(!rb&&basisMode!="p1_map")throw std::runtime_error("mapped velocity mode must be p1_map or residual_bf3");
  const char* nc=std::getenv("NODALS_MAPPED_NUT_CHI");hostNutChi=nc?std::stod(nc):0.;
  if(!std::isfinite(hostNutChi)||hostNutChi<0||hostNutChi>1)throw std::runtime_error("mapped nut chi outside [0,1]");
  const char* ng=std::getenv("NODALS_MAPPED_NUT_GEOMETRIC");hostNutGeo=ng?std::stoi(ng):(hostNutChi>0?1:0);
  if(hostNutGeo!=0&&hostNutGeo!=1)throw std::runtime_error("mapped nut geometric must be 0 or 1");
  if(hostNutChi>0&&!hostNutGeo)throw std::runtime_error("mapped nut reconstruction requires consistent geometric wall distance");
  const char* ns=std::getenv("NODALS_MAPPED_NUT_SHAPE");
  const std::string shape=ns?ns:"spalding";
  if(shape=="spalding")hostNutShape=0;
  else if(shape=="gradient_consistent")hostNutShape=1;
  else throw std::runtime_error("mapped nut shape must be spalding or gradient_consistent");
  const char* na=std::getenv("NODALS_MAPPED_NUT_AUDIT_EVERY");hostNutAuditEvery=na?std::stoi(na):25;
  if(hostNutAuditEvery<0)throw std::runtime_error("mapped nut audit interval must be nonnegative");
  const char* om=std::getenv("NODALS_MAPPED_OMEGA_BLEND");hostOmegaBlend=om?std::stod(om):0.;
  if(!std::isfinite(hostOmegaBlend)||hostOmegaBlend<0||hostOmegaBlend>1)throw std::runtime_error("mapped omega blend outside [0,1]");
  if(hostOmegaBlend>0&&(hostNutChi!=0||!hostNutGeo||th<=0))throw std::runtime_error("mapped omega requires positive theta, geometric distance and nut chi=0");
  check(cudaMemcpyToSymbol(deviceOmegaBlend,&hostOmegaBlend,sizeof(hostOmegaBlend)));
  if(rb&&(hostNutChi!=0||hostOmegaBlend!=0||!hostNutGeo))throw std::runtime_error("residual_bf3 requires original SST viscosity, P1 omega and geometric distance");
  const char* r2=std::getenv("NODALS_F2_ROBIN_CLOSURE");
  const std::string robinMode=r2?r2:"auto";
  if(robinMode!="auto"&&robinMode!="mapped_target")throw std::runtime_error("NODALS_F2_ROBIN_CLOSURE must be auto or mapped_target");
  hostRobinT2=robinMode=="mapped_target"?1:0;
  if(hostRobinT2&&(th!=0||rb||hostNutGeo||hostNutChi!=0||hostOmegaBlend!=0))throw std::runtime_error("T2 requires unmapped original volume basis and SST");
  check(cudaMemcpyToSymbol(deviceRobinT2,&hostRobinT2,sizeof(hostRobinT2)));
  if(th==0&&!rb){if(hostNutChi>0||hostNutGeo)throw std::runtime_error("mapped nut mode requires positive mapped theta");return;}
  if(hostNutGeo){const char* method=std::getenv("SST_WALL_DISTANCE_METHOD");if(!method||std::string(method)!="geometric")throw std::runtime_error("mapped nut mode requires wall_distance.method=geometric");}
  check(cudaMemcpyToSymbol(deviceNutChi,&hostNutChi,sizeof(hostNutChi)));
  check(cudaMemcpyToSymbol(deviceNutGeo,&hostNutGeo,sizeof(hostNutGeo)));
  check(cudaMemcpyToSymbol(deviceNutShape,&hostNutShape,sizeof(hostNutShape)));
  const char* h=std::getenv("NODALS_MAPPED_HPLUS");double hp=h?std::stod(h):0.;if(!(hp>0&&hp<=10000))throw std::runtime_error("mapped hplus must be positive and <=10000");
  if(M.h.nhex||M.h.ninterface||!M.h.ntet)throw std::runtime_error("mapped mode requires layered pure-tet +X pipe");
  hostConfig=config(hp,th);hostConfig.residualBF3=rb?1:0;double R=0,r1=0;for(auto p:M.points)R=std::max(R,std::hypot(p.y,p.z));for(auto p:M.points){double r=std::hypot(p.y,p.z);if(r<R-1e-9)r1=std::max(r1,r);}if(!(R>r1&&r1>0))throw std::runtime_error("mapped first ring not identified");
  hostMask.assign(M.h.ntet,0);int count=0;for(size_t c=0;c<M.h.ntet;++c){unsigned bits=0;int nwall=0,ninner=0;for(int a=0;a<4;++a){const auto p=M.points[M.tets[c].v[a]];double r=std::hypot(p.y,p.z);if(std::abs(r-R)<1e-9)++nwall;else if(std::abs(r-r1)<1e-9){++ninner;bits|=1u<<a;}}if(nwall){if(ninner+nwall!=4||!ninner)throw std::runtime_error("mapped wall-layer tet crosses more than two rings");hostMask[c]=(unsigned char)bits;++count;}}
  if(!count)throw std::runtime_error("mapped wall layer empty");
  hostQ.clear();for(unsigned b=0;b<16;++b)for(int f=-1;f<4;++f){int ix=5*b+f+1;hostOffset[ix]=(int)hostQ.size();if(!b||b==15)continue;for(auto z:quadrature(b,hostConfig,6,5,f)){NativeQ nq{};for(int a=0;a<4;++a)nq.l[a]=z.l[a];nq.w=z.w;basis(z.l,b,hostConfig,1,nq.p[0],nq.g[0]);basis(z.l,b,hostConfig,0,nq.p[1],nq.g[1]);hostQ.push_back(nq);}}hostOffset[80]=(int)hostQ.size();
  check(cudaMalloc((void**)&mask,hostMask.size()));check(cudaMemcpy(mask,hostMask.data(),hostMask.size(),cudaMemcpyHostToDevice));check(cudaMalloc((void**)&q,hostQ.size()*sizeof(NativeQ)));check(cudaMemcpy(q,hostQ.data(),hostQ.size()*sizeof(NativeQ),cudaMemcpyHostToDevice));check(cudaMemcpyToSymbol(deviceConfig,&hostConfig,sizeof(hostConfig)));check(cudaMemcpyToSymbol(deviceMasks,&mask,sizeof(mask)));check(cudaMemcpyToSymbol(deviceQ,&q,sizeof(q)));check(cudaMemcpyToSymbol(deviceOffset,hostOffset,sizeof(hostOffset)));
  std::printf("NODALS_MAPPED_NUT_CONFIG chi=%.12g geometric=%d anchor=LOCAL_INNER_GROUP_SST shape=%s auditEvery=%d status=EXPERIMENTAL\n",hostNutChi,hostNutGeo,hostNutShape?"GRADIENT_CONSISTENT":"FPRIME_MINUS_ONE",hostNutAuditEvery);
  std::printf("NODALS_MAPPED_NUT_B_CONFIG mode=%s chi=%.12g wallGradientRatio=%.12g theta=%.12g hplus=%.12g status=EXPERIMENTAL\n",hostNutShape?"gradient_consistent":"spalding",hostNutChi,mapped_gradient_ratio(0.,hostConfig),th,hp);
  std::printf("NODALS_MAPPED_OMEGA_CONFIG blend=%.12g trial=WALL_NORMAL_HARMONIC_PICARD test=P1 core=P1 nut=ORIGINAL_SST_WHEN_ENABLED status=EXPERIMENTAL\n",hostOmegaBlend);
  if(rb)std::printf("NODALS_RESIDUAL_BF3_CONFIG theta=%.12g hplus=%.12g firstLayerCells=%d amplitude=COUPLED_GALERKIN_FACE_DOF wallTrace=UNCHANGED fit=AFFINE_PLUS_LAYER_AXIAL_FACE_MODES status=EXPERIMENTAL\n",th,hp,count);
  std::printf("NODALS_MAPPED_CONFIG theta=%.12g hplus=%.12g cells=%d quadratureRecords=%zu ringThickness=%.12g basis=%s status=EXPERIMENTAL\n",th,hp,count,hostQ.size(),R-r1,rb?"RESIDUAL_BF3_AXIAL":"AXIAL_P1_ONLY_FROZEN");
 }
};
__device__ __forceinline__ unsigned mask(int c){return deviceMasks?deviceMasks[c]:0;}
__device__ __forceinline__ bool mapped_robin(int c){return deviceRobinT2||mask(c)!=0;}
__device__ __forceinline__ void range(unsigned m,int f,int&b,int&e){int i=5*m+f+1;b=deviceOffset[i];e=deviceOffset[i+1];}
__device__ __forceinline__ bool residual_fit_face(int c,int a){return deviceConfig.residualBF3&&residual_face(mask(c),a);}
__device__ __forceinline__ double weight_x(int c,const double l[4],int a){unsigned m=mask(c);if(a<4&&!m)return l[a];double p[8],g[8][3];basis(l,m,deviceConfig,0,p,g);return p[a];}
__device__ __forceinline__ void axial(int c,const double l[4],const double I[9],double p[8],double gp[8][3]){double g[8][3];basis(l,mask(c),deviceConfig,0,p,g);physical(g,I,gp);}
inline bool active(){return hostConfig.theta>0||hostConfig.residualBF3!=0;}
inline unsigned hmask(int c){return active()?hostMask.at(c):0;}
// Return integral of mapped-minus-original axial trace, normalized by area.
inline double face_delta(unsigned m,int f,int a){double s=0;int i=5*m+f+1;for(int k=hostOffset[i];k<hostOffset[i+1];++k)s+=2*hostQ[k].w*(hostQ[k].p[1][a]-hostQ[k].p[0][a]);return s;}
}
