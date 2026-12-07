#pragma once
#include "hex_geometry.hpp"
#include "native_sst/physics/sst2003m_distance_core.hpp"
#include "native_sst/transport/portable/reciprocal_tau.hpp"
#include "native_sst/transport/portable/transport_core.hpp"
namespace h3 {
using namespace hx;
struct Coeff { double diffusion,reaction,source,nut,omega; V wind; };
struct Params {double nu=.05, radius=.5, kfloor=1e-12, ofloor=1e-8; int polygon_count=0; double planes[32][3]={}; int mode=0, reciprocal=1,lump=1, order=3, split=0;}; // mode 0 MMS, 1 k, 2 omega/tau
HX_HD inline Coeff evaluate(const Q&q,const V U[8],const double K[8],const double W[8],Params p,V correction=V{},const double*gradientCorrection=nullptr,double geometricDistance=-1){
 Coeff c{};double gu[9]={},gk[3]={},gw[3]={},kv=0,wv=0;
 for(int i=0;i<8;i++){kv+=q.N[i]*K[i];wv+=q.N[i]*W[i];for(int d=0;d<3;d++){c.wind[d]+=q.N[i]*U[i][d];gk[d]+=q.grad[i][d]*K[i];gw[d]+=q.grad[i][d]*W[i];for(int a=0;a<3;a++)gu[3*a+d]+=U[i][a]*q.grad[i][d];}}
 for(int d=0;d<3;d++)c.wind[d]+=correction[d];if(gradientCorrection)for(int d=0;d<9;d++)gu[d]+=gradientCorrection[d];
 if(p.mode==3){c.wind=V{};c.diffusion=p.nu;return c;}
 if(p.mode==0){c.diffusion=p.nu;c.reaction=.4;c.source=.4*(2+.1*q.x[0]+.2*q.x[1]+.3*q.x[2])+.1*c.wind[0]+.2*c.wind[1]+.3*c.wind[2];return c;}
 // W is the actual transported variable, tau in reciprocal mode; never interpolate omega in that mode.
 if(p.reciprocal){double inv=1/wv;for(int d=0;d<3;d++)gw[d]=-inv*inv*gw[d];wv=inv;}
 double dist=p.radius-sqrt(q.x[0]*q.x[0]+q.x[1]*q.x[1]); // circular verification geometry ONLY
 if(p.polygon_count){dist=1e10;for(int i=0;i<p.polygon_count;i++)dist=fmin(dist,p.planes[i][2]-p.planes[i][0]*q.x[0]-p.planes[i][1]*q.x[1]);}
 if(geometricDistance>=0)dist=geometricDistance;
 auto ss=nodals::sst2003m::evaluate_at_distance(dist,p.radius,p.nu,gu,kv,wv,gk,gw,p.kfloor,p.ofloor,1);
 auto a=nodals::transport::volume_coefficients<double>(p.mode,1,1.,ss);
 c.diffusion=p.nu+a.diffusion;c.reaction=a.reaction;c.source=a.source;c.nut=ss.nut;c.omega=wv;
 if(p.mode==2&&p.reciprocal){auto t=nodals::tau::coefficients(c.diffusion,wv,gw,ss.beta,ss.omegaProductionAudit,ss.omegaCrossAudit);c.reaction=t.reaction;c.source=t.source;}
 return c;
}
// Strong residual div(nu * dev(grad u)) for one component basis N_j e_b.
HX_HD inline double strong_viscous(const Q&q,int j,int a,int b,double nu,V gn){
 double lap=q.H[j][0][0]+q.H[j][1][1]+q.H[j][2][2];
 return nu*((a==b?lap:0)+q.H[j][a][b]/3.)+(a==b?dot(q.grad[j],gn):0)+q.grad[j][a]*gn[b]-(2./3)*q.grad[j][b]*gn[a];
}
}
