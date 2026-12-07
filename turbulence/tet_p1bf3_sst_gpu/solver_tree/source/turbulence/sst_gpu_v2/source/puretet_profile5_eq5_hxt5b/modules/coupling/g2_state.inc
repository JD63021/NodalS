// T5C is opt-in. Bounds are constant for the entire run, referenced to
// prescribed inlet omega, not the previous (possibly damaged) solution.
inline bool tau_bounded_local_host(){const char* p=std::getenv("NODALS_TAU_BOUNDED_LOCAL");return p && std::string(p)=="1";}
inline double tau_bound_option(const char* name,double fallback){
 const char* p=std::getenv(name);if(!p||!*p)return fallback;
 std::size_t used=0;const std::string s(p);const double v=std::stod(s,&used);
 if(used!=s.size()||!std::isfinite(v)||v<1.)throw std::runtime_error(std::string(name)+" must be finite and >= 1");
 return v;
}
struct State {
  Dev<Real> k,omega,oldK,oldW,rhs;
  Dev<double> stats,wallStats;
  Dev<unsigned long long> clipK,clipW,diagAudit;
  Dev<unsigned char> q1Fixed;
  // Opt-in omega wall value projection; never used by the k scalar solve.
  Dev<Real> strongWallSum,strongWallWeight;
  Dev<unsigned char> strongOmegaFixed;
  Dev<BF3BernsteinFace> bernsteinFaces;
  Dev<unsigned long long> bernsteinCounters;
  bool bernsteinReady=false;
  int nvert=0,ntotal=0;
  double kIn=0,omegaIn=0,prevMeanNut=-1;
  bool tauBoundedLocal=false;
  double tauMin=0,tauMax=0,tauStepFactor=2.,tauOmegaCap=0;
  unsigned long long totalKClips=0,totalOmegaClips=0;
  State(int n,int nvertIn,double bulk,double radius,const hxt5c::Options&O){
    nvert=nvertIn;ntotal=n;
    const double D=2*radius,Lt=O.lengthRatio*D;
    kIn=1.5*std::pow(O.intensity*bulk,2);
    omegaIn=std::sqrt(kIn)/(std::pow(hxt5c::C_MU,0.25)*Lt);
    std::vector<Real> hk((std::size_t)n,Real(0)),hw((std::size_t)n,Real(0));
    for(int i=0;i<nvert;++i){hk[(std::size_t)i]=(Real)kIn;hw[(std::size_t)i]=(Real)omegaIn;}
    k.upload(hk);omega.upload(hw);oldK.upload(hk);oldW.upload(hw);
    rhs.upload(std::vector<Real>((std::size_t)n,Real(0)));
    stats.upload(std::vector<double>(8,0));wallStats.upload(std::vector<double>(33,0));
    clipK.upload(std::vector<unsigned long long>(1,0));clipW.upload(std::vector<unsigned long long>(1,0));diagAudit.upload(std::vector<unsigned long long>(2,0));
    std::vector<unsigned char> qmask((std::size_t)n,0);
    for(int i=nvert;i<n;++i)qmask[(std::size_t)i]=1;
    q1Fixed.upload(qmask);
    const char* strongEnv=std::getenv("STAGE41_OMEGA_MODE");
    if(strongEnv && std::string(strongEnv)=="trace_log_strong"){
      strongWallSum.upload(std::vector<Real>((std::size_t)n,Real(0)));
      strongWallWeight.upload(std::vector<Real>((std::size_t)n,Real(0)));
      strongOmegaFixed.upload(qmask);
    }
    bernsteinCounters.upload(std::vector<unsigned long long>(6,0ULL));
    hxt5c::sync_sst_state_space_mode();
    hxt5c::sync_reciprocal_tau();
    if(hxt5c::reciprocal_tau_host()){
      tauBoundedLocal=tau_bounded_local_host();
      if(tauBoundedLocal){
        const double capFactor=tau_bound_option("NODALS_TAU_OMEGA_CAP_FACTOR",1000.);
        tauStepFactor=tau_bound_option("NODALS_TAU_STEP_FACTOR",2.);
        tauOmegaCap=capFactor*omegaIn;
        tauMin=1./tauOmegaCap;tauMax=1./O.omegaFloor;
        if(!(std::isfinite(tauOmegaCap)&&std::isfinite(tauMin)&&std::isfinite(tauMax)&&tauMin>0.&&tauMax>=tauMin))
          throw std::runtime_error("invalid T5C tau bounds");
        std::printf("NODALS_RECIPROCAL_TAU_BOUNDS omegaIn=%.12e omegaCapFactor=%.8g omegaCap=%.12e tauMin=%.12e tauMax=%.12e stepFactor=%.8g fixedWallExcluded=1\n",omegaIn,capFactor,tauOmegaCap,tauMin,tauMax,tauStepFactor);
      }
      std::printf("NODALS_RECIPROCAL_TAU_CONFIG enabled=1 unknown=TAU_P1 storage=PHYSICAL_NODAL_OMEGA wall=INVERSE_PROJECTED_OMEGA quadrature=TET24 positivity=%s\n",tauBoundedLocal?"LOCAL_BOUNDED_T5C":"GLOBAL_FRACTION_TO_BOUNDARY");
    }
    hxt5c::sync_sst_deviatoric_production(O.deviatoricProduction);
  }
};

