  hxt5c::assemble_equation(hxt5c::OMEGA_EQ,M,BH,inH,inT,wallH,pts,hc,tc,hv,tv,tg,ip,A,u0,u1,u2,S.k.p,S.oldW.p,vol,dg,wall,S.rhs,S.wallStats,bad,S.diagAudit,S.omegaIn,bulk,radius,nu,gamma,wallSampleFraction,O,outer,ifCache,calibratedOmega);
  if(strongOmegaWall){
    HXT1_CUDA(cudaMemset(bad.p,0,bad.n*sizeof(unsigned long long)));
    stage41_finish_strong_omega<<<(A.n+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(
      A.n,S.nvert,S.strongWallSum.p,S.strongWallWeight.p,
      scalarFixed.p,S.strongOmegaFixed.p,S.omega.p,(Real)O.omegaFloor,bad.p);
    HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
    unsigned long long nbad=0;
    HXT1_CUDA(cudaMemcpy(&nbad,bad.p,sizeof(nbad),cudaMemcpyDeviceToHost));
    if(nbad)throw std::runtime_error("trace_log_strong invalid wall projection count="+std::to_string(nbad));
    if(outer<=3 || outer%10==0){
      std::vector<unsigned char> hmask((std::size_t)S.nvert);
      HXT1_CUDA(cudaMemcpy(hmask.data(),S.strongOmegaFixed.p,(std::size_t)S.nvert,cudaMemcpyDeviceToHost));
      std::size_t wallVertices=0;
      for(unsigned char m:hmask)wallVertices+=(m!=0);
      const char* targetMode=std::getenv("NODALS_OMEGA_TRACE_TARGET");
      const std::string target=targetMode?targetMode:"legacy";
      const char* targetLabel=target=="independent_p1_five"?"INDEPENDENT_P1_FIVE_LOG":target=="independent_p1_ray"?"INDEPENDENT_P1_RAY_LOG":target=="independent_bf3_ray"?"INDEPENDENT_BF3_RAY_LOG":target=="shared_line_nut_mean"?"F2_SHARED_LINE_NUT_MEAN_LOG":
        (target=="shared_line_mean"?"F2_SHARED_LINE_MEAN_LOG":
        (target=="shared_point"?"F2_SHARED_INTERIOR_POINT3_LOG":"INTERIOR_POINT3_PURE_LOG"));
      std::printf("NODALS_OMEGA_STRONG_DIRICHLET it=%d wallVertices=%zu totalVertices=%d placement=PHYSICAL_WALL target=%s enforcement=FIXED_OMEGA_ROWS NITSCHE=OFF status=PASS\n",outer,wallVertices,S.nvert,targetLabel);
    }
  }
  hxt5c::LinearResult lw;
  if(reciprocalTau){
    // Keep S.omega in physical units throughout the rest of the solver.
    // Use persistent temporary tau only during the frozen scalar solve.
    static Dev<Real> tauCandidate;
    static Dev<unsigned long long> tauAudit;
    if(tauCandidate.n!=(std::size_t)A.n){tauCandidate.release();tauCandidate.allocate_zeros((std::size_t)A.n);}
    if(tauAudit.n!=13){tauAudit.release();tauAudit.allocate_zeros(13);}
    hxt5c::tau_inverse_vertices<<<(A.n+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(A.n,S.nvert,S.omega.p,tauCandidate.p,(Real)O.omegaFloor);
    lw=strong_omega_krylov(A,C,S.strongOmegaFixed,S.rhs.p,tauCandidate.p,red,O);
    unsigned long long audit[13]={};const double one=1.,inf=std::numeric_limits<double>::infinity();std::memcpy(audit,&one,sizeof(one));std::memcpy(audit+8,&inf,sizeof(inf));
    HXT1_CUDA(cudaMemcpy(tauAudit.p,audit,sizeof(audit),cudaMemcpyHostToDevice));
    tau_candidate_audit<<<(S.nvert+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(S.nvert,tauCandidate.p,S.oldW.p,S.strongOmegaFixed.p,(Real)O.omegaFloor,tauAudit.p);
    HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaMemcpy(audit,tauAudit.p,sizeof(audit),cudaMemcpyDeviceToHost));
    if(audit[2])throw std::runtime_error("nonfinite reciprocal tau candidate");
    double trialAlpha;std::memcpy(&trialAlpha,audit,sizeof(trialAlpha));
    const double alpha=S.tauBoundedLocal?1.:trialAlpha;
    if(S.tauBoundedLocal){
      tau_accept_bounded<<<(S.nvert+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(S.nvert,tauCandidate.p,S.oldW.p,S.strongOmegaFixed.p,(Real)O.omegaFloor,S.tauMin,S.tauMax,S.tauStepFactor,S.omega.p,tauAudit.p);
      HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaMemcpy(audit,tauAudit.p,sizeof(audit),cudaMemcpyDeviceToHost));
      if(audit[2])throw std::runtime_error("nonfinite or invalid T5C reciprocal tau state");
    }else{
      tau_accept<<<(S.nvert+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(S.nvert,tauCandidate.p,S.oldW.p,S.strongOmegaFixed.p,(Real)O.omegaFloor,alpha,S.omega.p);
      HXT1_CUDA(cudaGetLastError());
    }
    // Audit the actual accepted state, not only the unbounded Krylov candidate.
    hxt5c::tau_inverse_vertices<<<(A.n+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(A.n,S.nvert,S.omega.p,tauCandidate.p,(Real)O.omegaFloor);
    lw.rn=hxt5c::scalar_residual(A,S.strongOmegaFixed,S.rhs.p,tauCandidate.p,red);lw.rel=lw.rn/std::max(lw.r0,1e-300);
    const double rt=O.omegaLinearRtol>=0?O.omegaLinearRtol:O.linearRtol,at=O.omegaLinearAtol>=0?O.omegaLinearAtol:O.linearAtol;
    lw.ok=lw.rn<=std::max(at,rt*lw.r0);
    if(S.tauBoundedLocal){
      double minTau,maxOmega,maxWallOmega;std::memcpy(&minTau,audit+8,sizeof(double));std::memcpy(&maxOmega,audit+9,sizeof(double));std::memcpy(&maxWallOmega,audit+10,sizeof(double));
      std::printf("NODALS_RECIPROCAL_TAU it=%d alpha=1 nonpositiveCandidates=%llu acceptedResidual=%.12e acceptedRel=%.12e acceptedOK=%d mode=LOCAL_BOUNDED_T5C globalTrialAlpha=%.12g localLimited=%llu absLowerCandidates=%llu absUpperCandidates=%llu stepLower=%llu stepUpper=%llu minFreeTau=%.12e maxFreeOmega=%.12e maxWallOmega=%.12e atTauMin=%llu atTauMax=%llu\n",outer,audit[1],lw.rn,lw.rel,(int)lw.ok,trialAlpha,audit[3],audit[4],audit[5],audit[6],audit[7],minTau,maxOmega,maxWallOmega,audit[11],audit[12]);
    }else{
    std::printf("NODALS_RECIPROCAL_TAU it=%d alpha=%.12g nonpositiveCandidates=%llu acceptedResidual=%.12e acceptedRel=%.12e acceptedOK=%d\n",outer,alpha,audit[1],lw.rn,lw.rel,(int)lw.ok);
    }
  }else if(strongOmegaWall && O.s05aOmegaMode=="fgmres-fgs")lw=strong_omega_krylov(A,C,S.strongOmegaFixed,S.rhs.p,S.omega.p,red,O);
  else if(strongOmegaWall)lw=stage41_strong_omega_fgs(A,C,S.strongOmegaFixed,S.rhs.p,S.omega.p,O,outer);
  else lw=hxt5c::scalar_solve(A,C,scalarFixed,S.rhs.p,S.omega.p,red,O,outer,"omega");
  if(strongOmegaWall){
    HXT1_CUDA(cudaMemset(bad.p,0,bad.n*sizeof(unsigned long long)));
    stage41_verify_strong_omega<<<(S.nvert+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(
      S.nvert,S.strongWallSum.p,S.strongWallWeight.p,
      S.omega.p,(Real)O.omegaFloor,bad.p);
    HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
    unsigned long long violated=0;
    HXT1_CUDA(cudaMemcpy(&violated,bad.p,sizeof(violated),cudaMemcpyDeviceToHost));
    if(violated)throw std::runtime_error("trace_log_strong wall omega violation count="+std::to_string(violated));
    if(outer<=3 || outer%10==0)
      std::printf("NODALS_OMEGA_STRONG_VERIFY it=%d wallValueViolations=0 status=PASS\n",outer);
  }
  if(q1Transport&&A.n>S.nvert)hxt5c::zero_enrichment_kernel<<<(A.n-S.nvert+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>(S.nvert,A.n,S.omega.p);const bool omegaDiagNow=(!reciprocalTau && !compactQ1 && M.h.nhex==0 && M.h.ntet>0 && q1Transport && puretet_omega_diag::scheduled(outer));
  std::vector<Real> omegaDiagRaw;
  if(omegaDiagNow){omegaDiagRaw.resize((std::size_t)S.nvert);HXT1_CUDA(cudaMemcpy(omegaDiagRaw.data(),S.omega.p,(std::size_t)S.nvert*sizeof(Real),cudaMemcpyDeviceToHost));}
  if(!reciprocalTau && strongOmegaWall && !compactQ1 && q1Transport && M.h.nhex==0 && M.h.ntet>0)
    puretet_omega_csr_export::maybe_dump(outer,A,S,vol,dg,wall);
  HXT1_CUDA(cudaMemset(S.clipW.p,0,sizeof(unsigned long long)));hxt5c::floor_vertex_kernel<<<(M.h.nv+hxt4b::TPB-1)/hxt4b::TPB,hxt4b::TPB>>>((int)M.h.nv,(Real)O.omegaFloor,S.omega.p,S.clipW.p);
  if(bernsteinBF3)bf3_bernstein_apply(S,M,S.omega.p,S.oldW.p,(Real)O.omegaFloor,outer,"omega");
  HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
  if(omegaDiagNow){
    puretet_omega_diag::report(outer,M,A,S,vol,dg,wall,O,radius,omegaDiagRaw);
    puretet_matrix_exp1::print(outer,M,A,S,vol,dg,wall,radius);
    if(O.omegaWallMode==hxt5c::OMEGA_WALL_PROFILE5_EQ_SST){
      puretet_frozen_exp2::run(outer,M,A,C,scalarFixed,S,vol,dg,wall,lw,red,O,radius,omegaDiagRaw);
      puretet_gamma_exp3::run(outer,M,A,C,scalarFixed,S,vol,dg,wall,red,O,radius,omegaDiagRaw);
    }
  }

