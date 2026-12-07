// Inside namespace hxt5d. Existing common polynomial base and convection
// remain assembled. The mapped cells' turbulent term is suppressed by the
// caller; this kernel adds its complete mapped version and replaces the
// existing molecular/advection operators by component-dependent deltas.
__global__ void mapped_momentum_volume(const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,const std::int32_t*slot,
 const Real*u0,const Real*u1,const Real*u2,const Real*k,const Real*omega,Real*Ax,Real*Ay,Real*Az,std::uint64_t nc,double radius,double nu,double kFloor,double omegaFloor){
 using namespace ::nodals_mapped;int c=blockIdx.x,tid=threadIdx.x;if(c>=nc)return;unsigned m=mask(c);if(!m)return;
 __shared__ Real U[3][8],K[4],W[4];__shared__ double P[32][2][8],G[32][2][8][3],V[32][3],N[32],Wt[32];
 if(tid<8){int g=tv[c].g[tid];U[0][tid]=u0[g];U[1][tid]=u1[g];U[2][tid]=u2[g];if(tid<4){K[tid]=k[g];W[tid]=omega[g];}}__syncthreads();
 int a=tid/8,z=tid%8,b,e;range(m,-1,b,e);double X=0,Y=0;
 for(int q=b;q<e;q+=32){int n=((e-q)<32?(e-q):32);if(tid<n){const auto&v=deviceQ[q+tid];double gp[2][8][3],vel[3];auto ss=hxt5c::mapped_sst_state(c,pts,tc,tg,v.l,v.p,v.g,U,K,W,radius,nu,kFloor,omegaFloor,vel,gp,false);for(int j=0;j<3;++j)V[tid][j]=vel[j];for(int h=0;h<2;++h)for(int i=0;i<8;++i){P[tid][h][i]=v.p[h][i];for(int d=0;d<3;++d)G[tid][h][i][d]=gp[h][i][d];}N[tid]=ss.nut;Wt[tid]=v.w*tg[c].det;}__syncthreads();if(tid<64)for(int j=0;j<n;++j){double da=0,db=0,ca=0,cb=0;for(int d=0;d<3;++d){da+=G[j][1][a][d]*G[j][1][z][d];db+=G[j][0][a][d]*G[j][0][z][d];ca+=V[j][d]*G[j][1][z][d];cb+=V[j][d]*G[j][0][z][d];}X+=Wt[j]*((nu+N[j])*da+P[j][1][a]*ca);Y+=Wt[j]*((nu+N[j])*db+P[j][0][a]*cb);}__syncthreads();}
 if(tid<64){double old=0;const auto&g=tg[c];for(int j=0;j<3;++j){for(int d=0;d<3;++d)for(int h=0;h<3;++h)old+=nu*hxt2::c_tet_T[(((a*8+z)*3+j)*3+h)]*g.invJ[3*j+d]*g.invJ[3*h+d];for(int i=0;i<8;++i)for(int d=0;d<3;++d)old+=U[d][i]*g.invJ[3*j+d]*hxt4b::h4b_tet_convT[(((a*8+i)*8+z)*3+j)];}old*=g.det;int p=slot[(size_t)c*64+tid];atomicAdd(Ax+p,(Real)(X-old));atomicAdd(Ay+p,(Real)(Y-old));atomicAdd(Az+p,(Real)(Y-old));}
}
__global__ void mapped_momentum_inlet(const hxt5b::TetFacePlan*F,int nf,const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,const std::int32_t*slot,
 const Real*u0,const Real*u1,const Real*u2,const Real*k,const Real*omega,Real*Ax,Real*Ay,Real*Az,Real*rhsx,Real*rhsy,Real*rhsz,double inletX,double inletY,double inletZ,double radius,double nu,double kFloor,double omegaFloor){
 using namespace ::nodals_mapped;int fi=blockIdx.x,tid=threadIdx.x;if(fi>=nf)return;auto f=F[fi];int c=f.cell;unsigned m=mask(c);if(!m)return;
 __shared__ Real U[3][8],K[4],W[4];__shared__ double P[32][2][8],DN[32][2][8],N[32],Wt[32];if(tid<8){int g=tv[c].g[tid];U[0][tid]=u0[g];U[1][tid]=u1[g];U[2][tid]=u2[g];if(tid<4){K[tid]=k[g];W[tid]=omega[g];}}__syncthreads();
 int a=tid/8,z=tid%8,b,e;range(m,f.lf,b,e);double X=0,Y=0,RX=0,RY=0,in=fmax(0.,-(inletX*f.n[0]+inletY*f.n[1]+inletZ*f.n[2]));
 for(int q=b;q<e;q+=32){int n=((e-q)<32?(e-q):32);if(tid<n){const auto&v=deviceQ[q+tid];double gp[2][8][3],vel[3];auto ss=hxt5c::mapped_sst_state(c,pts,tc,tg,v.l,v.p,v.g,U,K,W,radius,nu,kFloor,omegaFloor,vel,gp,false);for(int h=0;h<2;++h)for(int i=0;i<8;++i){P[tid][h][i]=v.p[h][i];DN[tid][h][i]=0;for(int d=0;d<3;++d)DN[tid][h][i]+=gp[h][i][d]*f.n[d];}N[tid]=nu+ss.nut;Wt[tid]=2*v.w*f.area;}__syncthreads();if(tid<64)for(int j=0;j<n;++j){X+=Wt[j]*(in*P[j][1][a]*P[j][1][z]+N[j]*(-P[j][1][a]*DN[j][1][z]+DN[j][1][a]*P[j][1][z]));Y+=Wt[j]*(in*P[j][0][a]*P[j][0][z]+N[j]*(-P[j][0][a]*DN[j][0][z]+DN[j][0][a]*P[j][0][z]));}if(tid<8)for(int j=0;j<n;++j){RX+=Wt[j]*(in*P[j][1][tid]+N[j]*DN[j][1][tid]);RY+=Wt[j]*(in*P[j][0][tid]+N[j]*DN[j][0][tid]);}__syncthreads();}
 if(tid<64){int p=slot[(size_t)c*64+tid];atomicAdd(Ax+p,(Real)X);atomicAdd(Ay+p,(Real)Y);atomicAdd(Az+p,(Real)Y);}if(tid<8){int id=tv[c].g[tid];atomicAdd(rhsx+id,(Real)(RX*inletX));atomicAdd(rhsy+id,(Real)(RY*inletY));atomicAdd(rhsz+id,(Real)(RY*inletZ));}
}
