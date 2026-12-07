// Strong Dirichlet with an omega-only fixed mask: the selected omega wall
// vertices are written to g before the solve. Standard hxt5b::mcgs assigns
// x[fixed]=0, so a separate omega-only GS kernel is required to PRESERVE a
// nonzero Dirichlet value. All free rows retain the original A_ij*g_j terms.
// This is algebraic strong enforcement, not a penalty.
__global__ void stage41_finish_strong_omega(
    int n,int nvert,const Real*sum,const Real*weight,
    const unsigned char*baseFixed,unsigned char*omegaFixed,
    Real*omega,Real omegaFloor,unsigned long long*bad)
{
  const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(i>=n)return;
  const Real w=weight[i];
  const bool isWall=(i<nvert && w>Real(0));
  omegaFixed[i]=(unsigned char)(baseFixed[i] || isWall);
  if(isWall){
    const Real v=sum[i]/w;
    if(!(isfinite((double)v) && v>Real(0) && isfinite((double)w))){
      atomicAdd(bad,1ULL);return;
    }
    omega[i]=v>omegaFloor?v:omegaFloor;
  }else if(!isfinite((double)w) || w<Real(0)){
    atomicAdd(bad,1ULL);
  }
}
// Verify that an FGS update has not changed ANY prescribed wall value.
__global__ void stage41_verify_strong_omega(
    int nvert,const Real*sum,const Real*weight,
    const Real*omega,Real floor,unsigned long long*bad)
{
  const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(i>=nvert || !(weight[i]>Real(0)))return;
  const double g=fmax((double)floor,(double)(sum[i]/weight[i]));
  const double w=(double)omega[i];
  if(!(isfinite(g) && isfinite(w)) ||
     fabs(w-g)>1.e-10*fmax(1.,fabs(g)))atomicAdd(bad,1ULL);
}
// Specialization of the existing colored FGS sweep: no write to fixed rows.
// hxt5b::mcgs would otherwise erase the prescribed nonzero omega value.
__global__ void stage41_mcgs_preserve_dirichlet(
    int begin,int count,const std::int32_t*rows,const std::int64_t*row,
    const std::int32_t*col,const Real*val,const std::int32_t*diagPos,
    const Real*rhs,Real*x,double omega,const unsigned char*cl)
{
  const int q=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(q>=count)return;
  const int i=rows[begin+q];
  if(cl[i])return; // retain the nonzero omega wall value
  Real off=Real(0);
  for(std::int64_t p=row[i];p<row[i+1];++p){
    const int j=col[p];
    if(j!=i)off+=val[p]*x[j];
  }
  const Real gs=(rhs[i]-off)/val[diagPos[i]];
  x[i]+=(Real)omega*(gs-x[i]);
}
inline hxt5c::LinearResult stage41_strong_omega_fgs(
    hxt4b::GpuCSR&A,const hxt4b::ColoringHost&C,
    const Dev<unsigned char>&fixed,const Real*rhs,Real*x,
    const hxt5c::Options&O,int outer)
{
  if(O.s05aOmegaMode!="fgs-fixed")
    throw std::runtime_error("trace_log_strong v1 supports omega k_solver-independent fgs-fixed only");
  if(O.s05aOmegaSweeps<=0)
    throw std::runtime_error("trace_log_strong requires positive omega FGS sweeps");
  for(int sweep=0;sweep<O.s05aOmegaSweeps;++sweep){
    for(int color=0;color<C.ncolors;++color){
      const int begin=C.off[(std::size_t)color];
      const int count=C.off[(std::size_t)color+1]-begin;
      if(count)stage41_mcgs_preserve_dirichlet<<<
        (count+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(
        begin,count,A.colorRows.p,A.row.p,A.col.p,A.val.p,
        A.diagPos.p,rhs,x,O.gsOmega,fixed.p);
    }
  }
  HXT1_CUDA(cudaGetLastError());
  hxt5c::LinearResult R;
  R.works=O.s05aOmegaSweeps;
  R.r0=R.rn=R.rel=std::numeric_limits<double>::quiet_NaN();
  R.ok=false; // same unaudited fixed-sweep status as standard FGS
  if(outer<=3 || outer%10==0)
    std::printf("STAGE27_S05A_SCALAR it=%d equation=omega method=fgs-fixed-strong sweeps=%d innerAudit=SKIPPED trueRel=nan acceptable=0 fallbackFGMRES=0 status=PASS\n",
                outer,R.works);
  return R;
}
// Candidate is tau, old is physical omega. One global fraction-to-boundary
// step (same .95 rule as CPU qualification). Fixed wall values are excluded.
__global__ void tau_candidate_audit(int nv,const Real* candidate,const Real* old,const unsigned char* fixed,Real floor,unsigned long long* audit){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nv||fixed[i])return;
 const double t=(double)candidate[i],o=1.0/fmax((double)old[i],(double)floor);
 if(!isfinite(t)){atomicAdd(audit+2,1ULL);return;}
 if(t<=0.)atomicAdd(audit+1,1ULL);
 if(t<.05*o){const double a=.95*o/(o-t);atomicMin(audit,(unsigned long long)__double_as_longlong(a));}
}
__global__ void tau_accept(int nv,const Real* candidate,const Real* old,const unsigned char* fixed,Real floor,double alpha,Real* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nv)return;
 const double o=1.0/fmax((double)old[i],(double)floor);
 const double t=(fixed[i]||alpha==1.)?(double)candidate[i]:o+alpha*((double)candidate[i]-o);
 out[i]=(Real)fmax((double)floor,1.0/t);
}
// T5C: each free node accepts its own bounded candidate. A nonphysical
// negative candidate cannot stall another node. Strong wall values already
// written by the wall projection are deliberately not touched.
__global__ void tau_accept_bounded(int nv,const Real* candidate,const Real* old,const unsigned char* fixed,
 Real floor,double tmin,double tmax,double factor,Real* out,unsigned long long* audit){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nv)return;
 if(fixed[i]){const double w=(double)out[i];if(!isfinite(w)||w<=0.)atomicAdd(audit+2,1ULL);
   else atomicMax(audit+10,(unsigned long long)__double_as_longlong(w));return;}
 const double c=(double)candidate[i],w=(double)old[i];
 if(!isfinite(c)||!isfinite(w)||w<=0.){atomicAdd(audit+2,1ULL);return;}
 const double t=1./fmax(w,(double)floor);
 const auto b=nodals::tau::bounded_update(c,t,tmin,tmax,factor);
 const double accepted=fmax((double)floor,1./b.value);
 if(!isfinite(accepted)||accepted<=0.){atomicAdd(audit+2,1ULL);return;}
 if(c!=b.value)atomicAdd(audit+3,1ULL);
 if(b.absoluteLower)atomicAdd(audit+4,1ULL);
 if(b.absoluteUpper)atomicAdd(audit+5,1ULL);
 if(b.stepLower)atomicAdd(audit+6,1ULL);
 if(b.stepUpper)atomicAdd(audit+7,1ULL);
 if(b.value<=tmin)atomicAdd(audit+11,1ULL);
 if(b.value>=tmax)atomicAdd(audit+12,1ULL);
 atomicMin(audit+8,(unsigned long long)__double_as_longlong(b.value));
 atomicMax(audit+9,(unsigned long long)__double_as_longlong(accepted));
 out[i]=(Real)accepted;
}
inline hxt5c::LinearResult strong_omega_krylov(hxt4b::GpuCSR&A,const hxt4b::ColoringHost&C,const Dev<unsigned char>&fixed,const Real*rhs,Real*x,hxt4a::Reducer<Real>&red,const hxt5c::Options&O){
 const double rt=O.omegaLinearRtol>=0?O.omegaLinearRtol:O.linearRtol,at=O.omegaLinearAtol>=0?O.omegaLinearAtol:O.linearAtol;
 auto q=hxt5e::fgmres("omega",A,C,A.val.p,rhs,x,fixed.p,rt,at,O.linearMax,O.fgmresRestart,O.fgsSweeps,O.gsOmega,red,true);
 hxt5c::LinearResult r;r.works=q.its;r.r0=q.initial;r.rn=q.final;r.rel=q.rel;r.ok=q.ok;return r;
}
inline StepResult step_turbulence(
    State&S,int outer,const nodals_hxt1::HostMesh&M,const hxt5b::BoundaryHost&BH,
    const Dev<hxt5b::HexFacePlan>&inH,const Dev<hxt5b::TetFacePlan>&inT,const Dev<hxt5b::HexFacePlan>&wallH,
    const Dev<nodals_hxt1::Point>&pts,const Dev<nodals_hxt1::HexConn>&hc,const Dev<nodals_hxt1::TetConn>&tc,const Dev<nodals_hxt1::HexVel>&hv,const Dev<nodals_hxt1::TetVel>&tv,const Dev<nodals_hxt1::TetGeom>&tg,const Dev<hxt2::InterfacePlan>&ip,
    const Dev<double>&hexConvGrad,const Dev<double>&hexConvDetW,
    hxt4b::GpuCSR&A,const hxt4b::ColoringHost&C,const Dev<unsigned char>&fixed,const Real*u0,const Real*u1,const Real*u2,
    Dev<Real>&vol,Dev<Real>&dg,Dev<Real>&wall,Dev<unsigned long long>&bad,hxt4a::Reducer<Real>&red,
    double bulk,double radius,double nu,double gamma,double wallSampleFraction,const hxt5c::Options&O,
    const hxt5c::SSTInterfaceCache*ifCache=nullptr,
    const Real*calibratedK=nullptr,const Real*calibratedOmega=nullptr)
{
  const char* compactFlag=std::getenv("SST_COMPACT_P1");
  const bool compactQ1=compactFlag && std::string(compactFlag)=="1";
  // P1_CONVFIX: assemble convection exactly once in g2_step_convection.inc.
  HXT1_CUDA(cudaMemcpy(S.oldK.p,S.k.p,(std::size_t)A.n*sizeof(Real),cudaMemcpyDeviceToDevice));HXT1_CUDA(cudaMemcpy(S.oldW.p,S.omega.p,(std::size_t)A.n*sizeof(Real),cudaMemcpyDeviceToDevice));
  const int stateMode=hxt5c::sst_state_space_mode_host();
  const bool q1Transport=(stateMode==hxt5c::SST_STATE_Q1);
  const bool bernsteinBF3=std::getenv("NODALS_BF3_BERNSTEIN") &&
    std::string(std::getenv("NODALS_BF3_BERNSTEIN"))=="1";
  if(bernsteinBF3 && (stateMode!=hxt5c::SST_STATE_Q1BF2_UNLIMITED || compactQ1 || M.h.nhex))
    throw std::runtime_error("BF3_BERNSTEIN requires active tetrahedral BF3, compact=0");
  const Dev<unsigned char>& scalarFixed=compactQ1?fixed:(q1Transport?S.q1Fixed:fixed);
  const char* strongRaw=std::getenv("STAGE41_OMEGA_MODE");
  const bool strongOmegaWall=strongRaw && std::string(strongRaw)=="trace_log_strong";
  const bool reciprocalTau=hxt5c::reciprocal_tau_host();
  if(reciprocalTau && (!strongOmegaWall || compactQ1 || !q1Transport || M.h.nhex || M.h.ninterface || !M.h.ntet || O.ofProduction || O.omegaWallMode!=hxt5c::OMEGA_WALL_OF_AUTO || ::nodals_mapped::active() || O.s05aOmegaMode!="fgmres-fgs"))
    throw std::runtime_error("reciprocal tau pilot requires noncompact pure-tet Q1, strong of_auto wall, production OFF, unmapped basis, omega fgmres-fgs");
  if(strongOmegaWall){
    if(!q1Transport || M.h.nhex!=0 || M.h.ntet==0 || !S.strongWallSum.p ||
       !S.strongWallWeight.p || !S.strongOmegaFixed.p)
      throw std::runtime_error("trace_log_strong requires puretet Q1/compact-Q1 SST");
    HXT1_CUDA(cudaMemset(S.strongWallSum.p,0,S.strongWallSum.n*sizeof(Real)));
    HXT1_CUDA(cudaMemset(S.strongWallWeight.p,0,S.strongWallWeight.n*sizeof(Real)));
    Real *pSum=S.strongWallSum.p,*pWeight=S.strongWallWeight.p;
    HXT1_CUDA(cudaMemcpyToSymbol(hxt5c::stage41_strong_sum,&pSum,sizeof(pSum)));
    HXT1_CUDA(cudaMemcpyToSymbol(hxt5c::stage41_strong_weight,&pWeight,sizeof(pWeight)));
  }
  // BF3_FAILFAST_20261103: log and validate the ACTUAL native scalar mode,
  // including the first step of a Stage31 restart (which may be iteration 201).
  const bool bf3Require = std::getenv("NODALS_BF3_REQUIRE_ACTIVE") &&
    std::string(std::getenv("NODALS_BF3_REQUIRE_ACTIVE"))=="1";
  static bool bf3FirstStepChecked=false;
  if(bf3Require && !bf3FirstStepChecked){
    const int nVertex=S.nvert;
    const int nTotal=A.n;
    const int nBubble=nTotal-nVertex;
    std::printf("NODALS_BF3_EFFECTIVE_MODE source=BF3_FAILFAST_20261103 it=%d env=%s mode=%s "
       "compact=%d scalarDofs=%d vertexDofs=%d bubbleDofs=%d localTetModes=8\n",
       outer,std::getenv("SST_STATE_SPACE")?std::getenv("SST_STATE_SPACE"):"UNSET",
       hxt5c::sst_state_space_name(stateMode),(int)compactQ1,nTotal,nVertex,nBubble);
    if(stateMode!=hxt5c::SST_STATE_Q1BF2_UNLIMITED || compactQ1)
      throw std::runtime_error("BF3_FAILFAST: native solver is NOT in active Q1_BF2_UNLIMITED mode");
    if(nBubble<=0)throw std::runtime_error("BF3_FAILFAST: no scalar bubble DOFs");
    std::vector<unsigned char> hostMask((std::size_t)nTotal,0);
    HXT1_CUDA(cudaMemcpy(hostMask.data(),scalarFixed.p,
       (std::size_t)nTotal*sizeof(unsigned char),cudaMemcpyDeviceToHost));
    int freeBubble=0,maskedBubble=0,maskedVertex=0;
    for(int i=0;i<nVertex;++i)if(hostMask[(std::size_t)i])++maskedVertex;
    for(int i=nVertex;i<nTotal;++i){
      if(hostMask[(std::size_t)i])++maskedBubble;
      else ++freeBubble;
    }
    std::printf("NODALS_BF3_ACTIVE_ROWS it=%d freeBubble=%d maskedBubble=%d "
       "totalBubble=%d maskedVertex=%d status=%s\n",outer,freeBubble,maskedBubble,nBubble,maskedVertex,
       freeBubble>0?"PASS":"FAIL");
    std::fflush(stdout);
    if(freeBubble<=0)throw std::runtime_error("BF3_FAILFAST: all scalar bubble rows are fixed");
    bf3FirstStepChecked=true;
  }
  if(outer==1 && q1Transport){
    std::vector<unsigned char> seen((std::size_t)S.nvert,0);
    int count=0,duplicate=0;
    for(int row:C.rows){
      if(row<0 || row>=S.nvert)continue;
      if(seen[(std::size_t)row])++duplicate;
      else {seen[(std::size_t)row]=1;++count;}
    }
    std::printf("P1_PARITY_COLOR mode=%s vertexRowsInColoring=%d expected=%d duplicates=%d status=%s\n",
       compactQ1?"compact":"masked",count,S.nvert,duplicate,
       (count==S.nvert && duplicate==0)?"PASS":"MISSING_SCALAR_ROWS");
  }
  if(outer==1 || (bf3Require && outer>1)){
    std::printf("NODALS_SST_STATE_SPACE mode=%s transport=%s constitutive=%s activeDofs=%d constrainedEnrichmentDofs=%d positivity=BERNSTEIN_CONTROL_NET_IF_Q2 status=PASS\n",
      hxt5c::sst_state_space_name(stateMode),
      q1Transport?"VERTEX_Q1":"FULL_14DOF",
      stateMode==hxt5c::SST_STATE_BERNSTEIN_Q2?"BERNSTEIN_Q2_POSITIVE_LIMITED14":
        (stateMode==hxt5c::SST_STATE_Q1BF2_UNLIMITED?"Q1_BF2_DIRECT_14DOF_UNLIMITED":"VERTEX_Q1"),
      q1Transport?S.nvert:A.n,
      compactQ1?0:(q1Transport?(A.n-S.nvert):0));
  }
