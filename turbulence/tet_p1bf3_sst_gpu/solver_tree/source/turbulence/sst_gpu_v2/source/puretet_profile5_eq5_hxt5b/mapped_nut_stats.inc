// Accepted post-SST fields, same split quadrature as assembly. Not a separate
// closure or additional source term. One block per tet, 12 sums per block.
__device__ double mappedNutAudit[14];
__global__ void mapped_nut_audit_kernel(std::uint64_t nt,const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,const Real*u0,const Real*u1,const Real*u2,const Real*k,const Real*w,double radius,double nu,double kFloor,double wFloor){
 using namespace ::nodals_mapped;const int c=blockIdx.x,tid=threadIdx.x;if(c>=nt)return;const unsigned m=mask(c);if(!m)return;
 __shared__ Real U[3][8],K[4],W[4];__shared__ double sums[14][64];
 if(tid<8){int g=tv[c].g[tid];U[0][tid]=u0[g];U[1][tid]=u1[g];U[2][tid]=u2[g];if(tid<4){K[tid]=k[g];W[tid]=w[g];}}__syncthreads();
 int b,e;range(m,-1,b,e);double s[14]={};
 for(int q=b+tid;q<e;q+=64){const auto&v=deviceQ[q];double vel[3],gp[2][8][3];LocalSST raw;Real metric;
   const auto used=mapped_sst_state(c,pts,tc,tg,v.l,v.p,v.g,U,K,W,radius,nu,kFloor,wFloor,vel,gp,true,&raw,&metric);
   double wt=v.w*tg[c].det,kv=0;for(int a=0;a<4;++a)kv+=v.l[a]*K[a];kv=fmax(kv,kFloor);
   const double rawP=raw.nut*metric,usedP=used.nut*metric;
   double omP1=0,omMapped=0;double op[4],og[4][3];omega_map_trial(c,v.l,gp[0],W,wFloor,op,og);
   for(int a=0;a<4;++a){double wa=fmax((double)W[a],wFloor);omP1+=v.l[a]*wa;omMapped+=op[a]*wa;}
   const double z[14]={1.,(double)raw.nut,(double)used.nut,rawP,(double)raw.pk,usedP,(double)used.pk,kv*used.reactK,nu*used.strain*used.strain,usedP>used.pk?1.:0.,(double)raw.omegaProductionAudit,(double)used.omegaProductionAudit,omP1,omMapped};
   for(int j=0;j<14;++j)s[j]+=wt*z[j];
 }
 for(int j=0;j<14;++j)sums[j][tid]=s[j];__syncthreads();
 for(int stride=32;stride;stride/=2){if(tid<stride)for(int j=0;j<14;++j)sums[j][tid]+=sums[j][tid+stride];__syncthreads();}
 if(tid<14)atomicAdd(mappedNutAudit+tid,sums[tid][0]);
}
inline void mapped_nut_audit_maybe(std::uint64_t nt,const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,const Real*u0,const Real*u1,const Real*u2,const Real*k,const Real*w,double radius,double nu,double kFloor,double wFloor){
 static unsigned long long call=0;++call;int every=::nodals_mapped::hostNutAuditEvery;if(every<=0||(call!=1&&call%every))return;
 double a[14]={};HXT1_CUDA(cudaMemcpyToSymbol(mappedNutAudit,a,sizeof(a)));mapped_nut_audit_kernel<<<nt,64>>>(nt,pts,tc,tv,tg,u0,u1,u2,k,w,radius,nu,kFloor,wFloor);HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaMemcpyFromSymbol(a,mappedNutAudit,sizeof(a)));
 for(double x:a)if(!std::isfinite(x))throw std::runtime_error("nonfinite mapped nut audit");if(!(a[0]>0))throw std::runtime_error("empty mapped nut audit");
 if(::nodals_mapped::hostOmegaBlend>0)std::printf("NODALS_MAPPED_OMEGA_AUDIT statsCall=%llu blend=%.8g omegaP1Mean=%.12e omegaMappedMean=%.12e ratio=%.12e\n",call,::nodals_mapped::hostOmegaBlend,a[12]/a[0],a[13]/a[0],a[13]/a[12]);
 std::printf("NODALS_MAPPED_NUT_AUDIT statsCall=%llu chi=%.6g shape=%s volume=%.12e nutRawMean=%.12e nutUsedMean=%.12e pkRawUnlimited=%.12e pkRawLimited=%.12e pkUsedUnlimited=%.12e pkUsedLimited=%.12e kDestruction=%.12e molecularStrainDissipation=%.12e limiterVolumeFraction=%.12e omegaProdRaw=%.12e omegaProdUsed=%.12e status=PASS\n",call,::nodals_mapped::hostNutChi,::nodals_mapped::hostNutShape?"gradient_consistent":"spalding",a[0],a[1]/a[0],a[2]/a[0],a[3],a[4],a[5],a[6],a[7],a[8],a[9]/a[0],a[10],a[11]);
}
