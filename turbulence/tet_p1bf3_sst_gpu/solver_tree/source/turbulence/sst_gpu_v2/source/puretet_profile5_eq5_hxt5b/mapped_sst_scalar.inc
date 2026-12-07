// Included inside hxt5c after local_sst and transport coefficients.
// Shared implementation for mapped cells. k remains ordinary P1.
// Physical nodal omega unknowns and strong Dirichlet rows are unchanged.
__device__ __forceinline__ void omega_map_trial(int c,const double l[4],const double gp[][3],const Real W[4],double floor,double p[4],double g[4][3]){
 ::nodals_mapped::omega_basis(l,gp,::nodals_mapped::mask(c),W,floor,::nodals_mapped::deviceOmegaBlend,p,g);
}
__device__ __forceinline__ LocalSST mapped_raw_sst_state(
 int c,const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,
 const nodals_hxt1::TetGeom*tg,const double l[4],const double P[2][8],const double G[2][8][3],
 const Real U[3][8],const Real K[4],const Real W[4],double radius,double nu,double kFloor,double omegaFloor,
 double vel[3],double GP[2][8][3],bool geometric,Real gu[9]){
 using namespace ::nodals_mapped;
 physical(G[0],tg[c].invJ,GP[0]);physical(G[1],tg[c].invJ,GP[1]);
 for(int i=0;i<9;++i)gu[i]=0;Real gk[3]={},gw[3]={},kv=0,wv=0;double x=0,y=0;
 for(int i=0;i<3;++i){int b=i==0;vel[i]=0.;for(int a=0;a<8;++a){vel[i]+=U[i][a]*P[b][a];for(int d=0;d<3;++d)gu[3*i+d]+=U[i][a]*(Real)GP[b][a][d];}}
 for(int a=0;a<4;++a){auto p=pts[tc[c].v[a]];x+=l[a]*p.x;y+=l[a]*p.y;kv+=K[a]*(Real)l[a];wv+=W[a]*(Real)l[a];for(int d=0;d<3;++d){gk[d]+=K[a]*(Real)GP[0][a][d];gw[d]+=W[a]*(Real)GP[0][a][d];}}
 if(deviceOmegaBlend>0){double op[4],og[4][3];omega_map_trial(c,l,GP[0],W,omegaFloor,op,og);wv=0;for(int d=0;d<3;++d)gw[d]=0;
   for(int a=0;a<4;++a){Real wa=fmax(W[a],(Real)omegaFloor);wv+=wa*(Real)op[a];for(int d=0;d<3;++d)gw[d]+=wa*(Real)og[a][d];}}
 return local_sst((Real)x,(Real)y,(Real)radius,(Real)nu,gu,kv,wv,gk,gw,(Real)kFloor,(Real)omegaFloor,geometric?stage20_distance(tc,c,l):Real(-1));
}
// Both momentum and scalar assemblies call this one evaluator. The raw SST
// state at the projected point is evaluated with the same local (one-sided)
// mapped velocity gradient, geometric distance and ordinary P1 k/omega.
__device__ __forceinline__ LocalSST mapped_sst_state(
 int c,const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,
 const nodals_hxt1::TetGeom*tg,const double l[4],const double P[2][8],const double G[2][8][3],
 const Real U[3][8],const Real K[4],const Real W[4],double radius,double nu,double kFloor,double omegaFloor,
 double vel[3],double GP[2][8][3],bool geometric,LocalSST* rawOut=nullptr,Real* metricOut=nullptr){
 using namespace ::nodals_mapped;
 Real gu[9];auto q=mapped_raw_sst_state(c,pts,tc,tg,l,P,G,U,K,W,radius,nu,kFloor,omegaFloor,vel,GP,geometric||deviceNutGeo,gu);
 if(rawOut)*rawOut=q;
 if(deviceNutChi==0&&!metricOut)return q;
 const Real div=gu[0]+gu[4]+gu[8];
 const Real metric=c_sst_deviatoric_production?fmax(Real(0),q.strain*q.strain-Real(2./3.)*div*div):q.strain*q.strain;
 if(metricOut)*metricOut=metric;
 if(deviceNutChi==0)return q;
 const unsigned m=mask(c);const double t=inner_fraction(l,m);
 if(t>=1.-1e-14)return q; // exact one-sided interface identity
 double nutS=0;
 if(t>1e-14||deviceNutShape==1){
   double li[4],ip[2][8],ig[2][8][3],iv[3],igp[2][8][3];Real igu[9];
   if(deviceNutShape==1)gradient_inner_projection(l,m,t,li);else inner_projection(l,m,t,li);
   basis(li,m,deviceConfig,1,ip[0],ig[0]);basis(li,m,deviceConfig,0,ip[1],ig[1]);
   const auto anchor=mapped_raw_sst_state(c,pts,tc,tg,li,ip,ig,U,K,W,radius,nu,kFloor,omegaFloor,iv,igp,true,igu);
   if(deviceNutShape==1){
     const double ratio=mapped_gradient_ratio_from_basis(t,m,deviceConfig,P[1]);
     nutS=gradient_consistent_nut(ratio,anchor.nut,nu);
   }else nutS=anchor.nut*nut_shape_from_basis(t,m,deviceConfig,P[1]);
 }
 Real kv=0,wv=0;for(int a=0;a<4;++a){kv+=K[a]*(Real)l[a];wv+=W[a]*(Real)l[a];}
 const Real nt=(Real)((1-deviceNutChi)*q.nut+deviceNutChi*nutS);
 reconstruct_nut(q,nt,metric,fmax(kv,(Real)kFloor),fmax(wv,(Real)omegaFloor),(Real)nu,(Real)nodals::sst2003m::BETA_STAR);
 return q;
}
// Direct split wall-normal integration, with independent ordinary P1 scalars.
__device__ void mapped_scalar_volume(int c,unsigned mask,const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,
 const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,const std::int32_t*slot,
 const Real*u0,const Real*u1,const Real*u2,const Real*k,const Real*omega,Real*mat,Real*rhs,
 double radius,double nu,int equation,double kFloor,double omegaFloor){
 using namespace ::nodals_mapped;int tid=threadIdx.x,b,e;range(mask,-1,b,e);
 __shared__ Real U[3][8],K[4],W[4];__shared__ double d[32],r[32],s[32],L[32][4],OP[32][4],OG[32][4][3],VEL[32][3],WT[32];
 if(tid<8){int g=tv[c].g[tid];U[0][tid]=u0[g];U[1][tid]=u1[g];U[2][tid]=u2[g];if(tid<4){K[tid]=k[g];W[tid]=omega[g];}}__syncthreads();
 double M=0,R=0,gradDot=0;int a=tid/4,z=tid%4;const double ref[4][3]={{-1,-1,-1},{1,0,0},{0,1,0},{0,0,1}};
 if(tid<16){for(int j=0;j<3;++j){double ga=0,gb=0;for(int q=0;q<3;++q){ga+=ref[a][q]*tg[c].invJ[3*q+j];gb+=ref[z][q]*tg[c].invJ[3*q+j];}gradDot+=ga*gb;}}
 const bool om=equation==OMEGA_EQ&&deviceOmegaBlend>0;
 double ga[3]={},gz[3]={};if(tid<16&&om)for(int j=0;j<3;++j)for(int q=0;q<3;++q){ga[j]+=ref[a][q]*tg[c].invJ[3*q+j];gz[j]+=ref[z][q]*tg[c].invJ[3*q+j];}
 for(int q=b;q<e;q+=32){int n=((e-q)<32?(e-q):32);if(tid<n){const auto&v=deviceQ[q+tid];double vel[3],gp[2][8][3];auto ss=mapped_sst_state(c,pts,tc,tg,v.l,v.p,v.g,U,K,W,radius,nu,kFloor,omegaFloor,vel,gp,true);auto co=nodals::transport::volume_coefficients<Real>(equation,K_EQ,(Real)(tg[c].det*v.w),ss);d[tid]=co.diffusion;r[tid]=co.reaction;s[tid]=co.source;for(int j=0;j<4;++j)L[tid][j]=v.l[j];
 if(om){omega_map_trial(c,v.l,gp[0],W,omegaFloor,OP[tid],OG[tid]);for(int j=0;j<3;++j)VEL[tid][j]=vel[j];WT[tid]=tg[c].det*v.w;}}
 __syncthreads();if(tid<16)for(int j=0;j<n;++j){if(!om)M+=d[j]*gradDot+r[j]*L[j][a]*L[j][z];else{
 double dot=0,advDelta=0;for(int h=0;h<3;++h){dot+=ga[h]*OG[j][z][h];advDelta+=VEL[j][h]*(OG[j][z][h]-gz[h]);}
 // Replace the P1 molecular/convection contributions (already in base/conv)
 // with mapped-trial contributions, and use mapped trial in reaction/diffusion.
 M+=d[j]*dot+WT[j]*(nu*(dot-gradDot)+L[j][a]*advDelta)+r[j]*L[j][a]*OP[j][z];}}
 if(tid<4)for(int j=0;j<n;++j)R+=s[j]*L[j][tid];__syncthreads();}
 if(tid<16)atomicAdd(mat+p1_tet_slot_at(slot,c,a,z),(Real)M);if(tid<4)atomicAdd(rhs+tv[c].g[tid],(Real)R);
}
__device__ void mapped_scalar_inlet(const hxt5b::TetFacePlan&f,unsigned mask,const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,
 const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,const std::int32_t*slot,
 const Real*u0,const Real*u1,const Real*u2,const Real*k,const Real*omega,Real*mat,Real*rhs,double qIn,double inletX,double inletY,double inletZ,double radius,double nu,int eq,double kFloor,double omegaFloor){
 using namespace ::nodals_mapped;int c=f.cell,tid=threadIdx.x,b,e;range(mask,f.lf,b,e);__shared__ Real U[3][8],K[4],W[4];__shared__ double L[32][4],nue[32],w[32],OP[32][4],ODN[32][4];
 if(tid<8){int g=tv[c].g[tid];U[0][tid]=u0[g];U[1][tid]=u1[g];U[2][tid]=u2[g];if(tid<4){K[tid]=k[g];W[tid]=omega[g];}}__syncthreads();double dn[4]={};const double ref[4][3]={{-1,-1,-1},{1,0,0},{0,1,0},{0,0,1}};for(int a=0;a<4;++a)for(int j=0;j<3;++j)for(int d=0;d<3;++d)dn[a]+=ref[a][j]*tg[c].invJ[3*j+d]*f.n[d];double in=fmax(0.,-(inletX*f.n[0]+inletY*f.n[1]+inletZ*f.n[2])),M=0,R=0;int a=tid/4,z=tid%4;
 const bool om=eq==OMEGA_EQ&&deviceOmegaBlend>0;
 for(int q=b;q<e;q+=32){int n=((e-q)<32?(e-q):32);if(tid<n){const auto&v=deviceQ[q+tid];double vel[3],gp[2][8][3];auto ss=mapped_sst_state(c,pts,tc,tg,v.l,v.p,v.g,U,K,W,radius,nu,kFloor,omegaFloor,vel,gp,true);nue[tid]=nu+(eq==K_EQ?ss.sigmaK:ss.sigmaW)*ss.nut;w[tid]=2*f.area*v.w;for(int j=0;j<4;++j)L[tid][j]=v.l[j];if(om){double og[4][3];omega_map_trial(c,v.l,gp[0],W,omegaFloor,OP[tid],og);for(int j=0;j<4;++j)ODN[tid][j]=og[j][0]*f.n[0]+og[j][1]*f.n[1]+og[j][2]*f.n[2];}}
 __syncthreads();if(tid<16)for(int j=0;j<n;++j){double pz=om?OP[j][z]:L[j][z],dz=om?ODN[j][z]:dn[z];M+=w[j]*(in*L[j][a]*pz+nue[j]*(-L[j][a]*dz+dn[a]*pz));}if(tid<4)for(int j=0;j<n;++j)R+=w[j]*(in*L[j][tid]+nue[j]*dn[tid])*qIn;__syncthreads();}
 if(tid<16)atomicAdd(mat+p1_tet_slot_at(slot,c,a,z),(Real)M);if(tid<4)atomicAdd(rhs+tv[c].g[tid],(Real)R);
}
