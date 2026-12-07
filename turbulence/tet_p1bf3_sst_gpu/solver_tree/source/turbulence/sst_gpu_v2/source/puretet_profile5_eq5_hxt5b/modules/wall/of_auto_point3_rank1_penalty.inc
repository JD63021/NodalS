  // Keep the original sample_log and OF_AUTO branches intact.
  Real stage41OmegaTarget=stage41_sample_log ? oa.omegaLog : oa.omegaTarget;
  // A uses oa.omegaLog at pm.y with the shared face uTau. B replaces only
  // the strong trace target with the exact uniform-line mean of uTau/(0.12*y).
  // The existing point-3 reconstructions remain for diagnostics, not fitting.
  if(stage41_f2_face_fit && stage41_f2_line_inverse_y>0.)
    stage41OmegaTarget=(Real)(ut*stage41_f2_line_inverse_y/(0.4*sqrt(0.09)));
  // Pure log on valid rays and high-y+ centroids. Molecular limit at a low-y+
  // centroid (including zero velocity), using the existing OF_AUTO viscous term.
  if(stage41_auto_ray_report_y && stage41_auto_ray_report_y[fi]<0. && ut*pm.y/nu<10.)
    stage41OmegaTarget=fmax(oa.omegaVis,oa.omegaLog);
  if(stage41_auto_ray_report_y)stage41OmegaTarget=fmax(stage41OmegaTarget,(Real)omegaFloor);
  if(stage41_couette_point3){
    // u_tau is from the SAME five-point full tangential-vector Spalding fit
    // as momentum. No velocity inversion or additional k wall constraint.
    // pm.y is the physical interior omega-point-3 ray distance (also works
    // with the existing independent Stage32 omega ray).
    const double yp=(double)ut*pm.y/nu;
    if(!(isfinite(yp) && yp>=0.0)){
      atomicAdd(bad,1ULL);return;
    }
    double omegaEq;
    if(yp==0.0){
      // Exact viscous asymptote; avoids 0 * infinity at stagnant points.
      omegaEq=6.0*nu/(0.075*pm.y*pm.y);
    }else{
      // Existing generated 1D SST-2003m Couette table (log-y+ interpolated).
      // lookup_yplus uses the viscous asymptote below y+=0.05 and clamps
      // beyond the table maximum y+=3000. This is the original table policy.
      const auto tableState=hxt5c_table::lookup_yplus(yp);
      if(!tableState.ok){atomicAdd(bad,1ULL);return;}
      omegaEq=tableState.omegaPlus*(double)ut*(double)ut/nu;
    }
    if(!(isfinite(omegaEq) && omegaEq>0.0)){
      atomicAdd(bad,1ULL);return;
    }
    stage41OmegaTarget=(Real)omegaEq;
  }
  // STRONG WALL DIRICHLET: form a face-area, P1 lumped projection of the
  // *same* omegaLog point-3 target already used by Nitsche trace_log.
  // No wall omega matrix or RHS term is assembled in this mode.
  // Multiple incident faces share a vertex; their quadrature targets are
  // combined by positive P1 mass-lumping weights, independent of ordering.
  if(stage41_trace_log_strong){
    if(equation!=OMEGA_EQ)return;
    if(!stage41_strong_sum || !stage41_strong_weight ||
       !(isfinite((double)stage41OmegaTarget) && stage41OmegaTarget>Real(0))){
      atomicAdd(bad,1ULL);return;
    }
    const auto wallT=tv[f.cell];
    const int faceNodes[3]={hxt4a::h4_tet_face[f.lf][0],
                            hxt4a::h4_tet_face[f.lf][1],
                            hxt4a::h4_tet_face[f.lf][2]};
    const double lam[3]={hxt5b::QL0[q],hxt5b::QL1[q],hxt5b::QL2[q]};
    const double areaWeight=(double)hxt5b::QW12[q]*f.area;
    if(!(isfinite(areaWeight)&&areaWeight>0.)){
      atomicAdd(bad,1ULL);return;
    }
    double traceW=0.,traceTau=0.;
    for(int a=0;a<3;++a){
      const int gid=wallT.g[faceNodes[a]];
      const double w=areaWeight*lam[a];
      if(gid<0 || !(w>=0.) || !isfinite(w)){
        atomicAdd(bad,1ULL);return;
      }
      atomicAdd(stage41_strong_sum+gid,(Real)(w*(double)stage41OmegaTarget));
      atomicAdd(stage41_strong_weight+gid,(Real)w);
      traceW+=(double)omega[gid]*lam[a];
      if(c_reciprocal_tau)traceTau+=lam[a]/fmax((double)omega[gid],(double)omegaFloor);
    }
    if(c_reciprocal_tau)traceW=1./traceTau;
    if(wallStats){
      const double vw=areaWeight*ell;
      atomicAdd(wallStats+0,vw);
      atomicAdd(wallStats+1,(double)stage41OmegaTarget*vw);
      atomicAdd(wallStats+2,pm.y*ut/nu*vw);
      atomicAdd(wallStats+3,(double)wv*vw);
      atomicAdd(wallStats+4,traceW*vw);
      atomicAdd(wallStats+5,(double)oa.rey*vw);
      atomicAdd(wallStats+6,(double)oa.lamFrac*vw);
      atomicAdd(wallStats+7,(double)oa.omegaVis*vw);
      atomicAdd(wallStats+8,(double)oa.omegaLog*vw);
      atomicAdd(wallStats+9,(double)ss.pk*vw);
      atomicAdd(wallStats+10,(double)oa.pkAuto*vw);
      atomicAdd(wallStats+11,(double)(oa.nutSpalding/(Real)nu)*vw);
      atomicAdd(wallStats+12,(double)(ss.nut/(Real)nu)*vw);
    }
    return;
  }
  const double nuEff=(double)((Real)nu+ss.sigmaW*ss.nut);
  const double vweight=(double)hxt5b::QW12[q]*f.area*ell;
  const double coeff=penaltyGamma*nuEff/ell*vweight/ell;
  if(!(isfinite(nuEff)&&nuEff>0.0 && isfinite(coeff)&&coeff>0.0 &&
       isfinite((double)stage41OmegaTarget) && stage41OmegaTarget>Real(0))){
    atomicAdd(bad,1ULL);return;
  }
  if(stage41_trace_log){
#include "of_auto_trace_log_nitsche.inc"
    return;
  }
  if(equation==OMEGA_EQ){
    if(mappedOmegaPoint){
      // Petrov-Galerkin rank-one block: P1 test, frozen mapped omega trial.
      // Unlike the old symmetric block this is generally nonsymmetric.
      for(int a=0;a<4;++a){
        for(int b=0;b<4;++b){
          const Real v=(Real)::nodals_mapped::omega_point_matrix(coeff,l[a],omegaPointTrial[b]);
          atomicAdd(mat+p1_tet_slot_at(slot,(std::size_t)pm.cell,a,b),v);
        }
        atomicAdd(rhs+pm.g[a],(Real)::nodals_mapped::omega_point_rhs(coeff,l[a],stage41OmegaTarget));
      }
    }else{
      // Original point penalty, unchanged when omega mapping is disabled.
      for(int a=0;a<8;++a)for(int b=0;b<8;++b){
        const Real v=(Real)coeff*(Real)ph[a]*(Real)ph[b];
        atomicAdd(mat+p1_tet_slot_at(slot,(std::size_t)pm.cell,a,b),v);
      }
      for(int a=0;a<8;++a)
        atomicAdd(rhs+pm.g[a],(Real)coeff*(Real)ph[a]*stage41OmegaTarget);
    }
    if(wallStats){
      const double vw=vweight;
      atomicAdd(wallStats+0,vw);
      atomicAdd(wallStats+1,(double)stage41OmegaTarget*vw);
      atomicAdd(wallStats+2,pm.y*ut/nu*vw);
      atomicAdd(wallStats+3,(double)wv*vw);
      atomicAdd(wallStats+5,(double)oa.rey*vw);
      atomicAdd(wallStats+6,(double)oa.lamFrac*vw);
      atomicAdd(wallStats+7,(double)oa.omegaVis*vw);
      atomicAdd(wallStats+8,(double)oa.omegaLog*vw);
      atomicAdd(wallStats+9,(double)ss.pk*vw);
      atomicAdd(wallStats+10,(double)oa.pkAuto*vw);
      atomicAdd(wallStats+11,(double)(oa.nutSpalding/(Real)nu)*vw);
      atomicAdd(wallStats+12,(double)(ss.nut/(Real)nu)*vw);
    }
  }
  if(ofProduction){
    const Real dpk=(Real)prodScale*(oa.pkAuto-ss.pk);
    const Real nt=fmax(ss.nut,fmax(Real(1e-12)*(Real)nu,Real(1e-20)));
    const Real src=(equation==K_EQ)?dpk:(ss.gamma*dpk/nt);
    const Real vw=(Real)(vweight*wallVolumeScale);
    for(int a=0;a<8;++a)atomicAdd(rhs+pm.g[a],vw*src*(Real)ph[a]);
  }
