// One thread per line quadrature node: independent tangential velocity magnitude.
__global__ void f2_ray_integral_values(const hxt5b::TetFacePlan* F,
    const ::nodals::wall::rayfit::Node* nodes,int count,const nodals_hxt1::TetVel* tv,
    const Real*u0,const Real*u1,const Real*u2,double nu,double chi,::nodals::wall::rayfit::Data* data){
  int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(i>=count)return;
  const auto&a=nodes[i];const auto&v=tv[a.cell];const auto&f=F[a.face];
  using V=::nodals::wall::vector3::V3;V u{};const V n{f.n[0],f.n[1],f.n[2]};
  for(int b=0;b<(chi==0.&&!::nodals_mapped::deviceConfig.residualBF3?4:8);++b){
    double z=0.;if(b<4)z=a.l[b];else{z=27.;for(int j=0;j<4;++j)if(j!=b-4)z*=a.l[j];z*=chi;}
    const int ib=v.g[b];u.x+=(b<4||::nodals_mapped::residual_fit_face(a.cell,b)?::nodals_mapped::weight_x(a.cell,a.l,b):z)*(double)u0[ib];u.y+=z*(double)u1[ib];u.z+=z*(double)u2[ib];
  }
  double U=::nodals::wall::vector3::norm(::nodals::wall::vector3::tangent_projection(u,n));
  double ut=0,yp=0,beta=0;
  if(!::nodals::wall::spalding(U,a.y,nu,ut,yp,beta))ut=-1.;
  data[i]={U,ut};
}
// A single shared uTau per physical face, but NO vector averaging of the
// ray sample data before the nonlinear objective. Picard velocity is unchanged.
__global__ void f2_ray_integral_fit(const hxt5b::TetFacePlan* F,int nf,
    const hxt5b::TetWallQuadCache*qc,const nodals_hxt1::TetVel*tv,
    const ::nodals::wall::rayfit::Node*nodes,const ::nodals::wall::rayfit::Data*data,
    const int*offset,const Real*u0,const Real*u1,const Real*u2,double nu,double reportY,
    double*faceFit,unsigned long long*bad,const double*faceReportY){
  int fi=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(fi>=nf)return;
  using V=::nodals::wall::vector3::V3;
  const auto&f=F[fi];const auto&v=tv[f.cell];const V n{f.n[0],f.n[1],f.n[2]};
  if(faceReportY)reportY=fabs(faceReportY[fi]);
  const int begin=offset[fi],end=offset[fi+1];
  double ut=0,J=0;bool ok=::nodals::wall::rayfit::fit(nodes+begin,data+begin,end-begin,nu,ut,J);
  V pic{};double area=0.;
  for(int q=0;q<12;++q){const auto&ca=qc[(std::size_t)fi*12+q];area+=ca.w;
    for(int b=0;b<8;++b){int ib=v.g[b];double z=ca.w*ca.bp[b];pic.x+=ca.w*ca.bpx[b]*(double)u0[ib];pic.y+=z*(double)u1[ib];pic.z+=z*(double)u2[ib];}}
  if(!(area>0&&reportY>0))ok=false;
  double speed=::nodals::wall::vector3::norm(::nodals::wall::vector3::tangent_projection(::nodals::wall::vector3::times(1./area,pic),n));
  double meanU=0.,sumw=0.;for(int i=begin;i<end;++i){meanU+=nodes[i].w*data[i].speed;sumw+=nodes[i].w;}
  meanU/=sumw;
  const double floor=1.e-6*fmax(meanU,1.);
  double beta=ut==0.?nu/reportY:(speed>floor?ut*ut/speed:(meanU>1.e-14?ut*ut/meanU:nu/reportY));
  if(::nodals_mapped::mapped_robin(f.cell)&&ut>0.)beta=::nodals_mapped::robin_cap(beta,ut,nu,reportY);
  if(!ok||!isfinite(beta)||!(beta>0)||!isfinite(speed)||!isfinite(ut)){
    unsigned long long prev=atomicAdd(bad,1ULL);if(prev<16)printf("NODALS_F2_RAY_INVALID face=%d beta=%.17g ut=%.17g nodes=%d\n",fi,beta,ut,end-begin);
    beta=-1.;ut=0.;
  }
  faceFit[(std::size_t)3*fi]=beta;faceFit[(std::size_t)3*fi+1]=ut;faceFit[(std::size_t)3*fi+2]=reportY*ut/nu;
}
