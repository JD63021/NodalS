// Compiled inside smp namespace, after the mixed precision buffer/kernels.
#ifdef SMP_PMIS
// Reproduce host refresh: sum in FP64, then cast to FP32 (not FP32 L1 sum).
K void pmis_refresh_device_rows(int n,View<float> s,float* v,float* d,float* l,int* bad){LOOP(n){float z=0,di=0;for(int k=s.r[i];k<s.r[i+1];++k){float x=s.v[k];v[k]=float(x);if(!isfinite(v[k]))atomicExch(bad,1);z+=fabsf(x);if(s.c[k]==i)di=x;}d[i]=float(di);l[i]=float(z);if(!(d[i]>0&&l[i]>0&&isfinite(d[i])&&isfinite(l[i])))atomicExch(bad,1);}}
struct PMISSession {
 std::unique_ptr<hxt4c::HybridAMG<float>> mg;
 std::unique_ptr<Buf<float>> rhs,sol;
 std::vector<int> row,col,level_sizes;
 size_t bytes=0;int updates=0;
 template<class T> static size_t sz(const hxt4c::Buf<T>& b){return b.n*sizeof(T);}
 template<class T> static size_t common(const T& a){return sz(a.row)+sz(a.col)+sz(a.diagPos)+sz(a.val)+sz(a.diag)+sz(a.l1)+sz(a.tmp)+sz(a.r)+sz(a.corr)+sz(a.color.rows);}
 void build(Desc s,int smoother,float theta,int pmax,int terminal,float omega,int sweeps){
  hxt4c::HybridFineHost f;auto&a=f.A;a.n=s.n;a.row.assign(s.r,s.r+s.n+1);a.col.assign(s.c,s.c+s.nnz);a.val.assign(s.v,s.v+s.nnz);a.diag.resize(s.n);f.diagPos.resize(s.n);f.entryRow.resize(s.nnz);
  for(int i=0;i<s.n;i++){auto p=std::lower_bound(s.c+s.r[i],s.c+s.r[i+1],i);if(p==s.c+s.r[i+1]||*p!=i)throw std::runtime_error("PMIS missing diagonal");int k=p-s.c;if(!(s.v[k]>0))throw std::runtime_error("PMIS nonpositive diagonal");a.diag[i]=s.v[k];f.diagPos[i]=k;std::fill(f.entryRow.begin()+s.r[i],f.entryRow.begin()+s.r[i+1],i);}
  // Avoid the upstream builder's mandatory first coarsening for tiny matrices by using a valid identity transfer.
  nodals_gpu::SAHierarchyHost H;
  if(s.n<=terminal){nodals_gpu::SATransferHost P;P.nFine=P.nCoarse=s.n;P.row.resize(s.n+1);P.col.resize(s.n);P.val.assign(s.n,1.f);for(int i=0;i<s.n;i++)P.row[i]=P.col[i]=i;P.row[s.n]=s.n;H.P.push_back(std::move(P));H.csr.push_back(a);H.terminal_n=s.n;H.terminal_inv=nodals_gpu::dense_inverse_cholesky(a);H.fineLambda=1;H.levelLambda={1};}
  else H=nodals_gpu::build_cf_hierarchy_from_csr(a,theta,pmax,"exti",false,terminal,0);
  hxt4c::AMGOptions o;o.smoother=smoother==1?"mcgs":(smoother==2?"l1jacobi":"jacobi");o.jacobiOmega=omega;o.jacobiFineSweeps=o.jacobiCoarseSweeps=sweeps;o.mcgsFineSweeps=o.mcgsCoarseSweeps=sweeps;o.mcgsOrder="symmetric";
  mg.reset();rhs.reset();sol.reset();mg=std::make_unique<hxt4c::HybridAMG<float>>(f,H,-1,o);rhs=std::make_unique<Buf<float>>(s.n);sol=std::make_unique<Buf<float>>(s.n);row.assign(s.r,s.r+s.n+1);col.assign(s.c,s.c+s.nnz);level_sizes={s.n};bytes=common(mg->fine)+sz(mg->fine.entryRow)+sz(mg->terminalInv);for(auto&l:mg->L){bytes+=common(*l)+sz(l->b)+sz(l->x);level_sizes.push_back(l->n);}for(auto&p:mg->P)bytes+=sz(p->row)+sz(p->col)+sz(p->val);updates=0;
  printf("PMIS_REUSE hierarchy_bytes=%zu fine_rows=%d levels=%zu smoother=%s\n",bytes+2*size_t(s.n)*sizeof(float),s.n,level_sizes.size(),o.smoother.c_str());
 }
 void refresh(Desc s,bool fine){if(row.size()!=size_t(s.n+1)||col.size()!=size_t(s.nnz)||!std::equal(row.begin(),row.end(),s.r)||!std::equal(col.begin(),col.end(),s.c))throw std::runtime_error("PMIS fixed Schur graph changed");++updates;if(!fine)return;
  // Current S is uploaded separately for FP32 PCG. Only the fine smoother snapshot changes.
  auto&f=mg->fine;std::vector<float> v(s.v,s.v+s.nnz),d(s.n),l(s.n);for(int i=0;i<s.n;i++){float z=0;for(int k=s.r[i];k<s.r[i+1];k++){z+=std::abs(s.v[k]);if(s.c[k]==i)d[i]=float(s.v[k]);}l[i]=float(z);if(!(d[i]>0&&l[i]>0))throw std::runtime_error("PMIS fine refresh nonpositive diagonal");}ck(cudaMemcpy(f.val.p,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice));ck(cudaMemcpy(f.diag.p,d.data(),d.size()*sizeof(float),cudaMemcpyHostToDevice));ck(cudaMemcpy(f.l1.p,l.data(),l.size()*sizeof(float),cudaMemcpyHostToDevice));
 }
 void refresh_device(Desc s,View<float> device,bool fine,bool audit,float* traffic){if(row.size()!=size_t(s.n+1)||col.size()!=size_t(s.nnz)||!std::equal(row.begin(),row.end(),s.r)||!std::equal(col.begin(),col.end(),s.c))throw std::runtime_error("PMIS fixed Schur graph changed");++updates;if(!fine)return;auto&f=mg->fine;Buf<int> bad(1);RUN(pmis_refresh_device_rows,s.n,device,f.val.p,f.diag.p,f.l1.p,bad.p);int q;bad.get(&q);if(q)throw std::runtime_error("PMIS device fine refresh invalid diagonal/L1");*traffic+=sizeof(int);
  if(audit){std::vector<float> hv(s.nnz);std::vector<float> vv(s.nnz),dd(s.n),ll(s.n);ck(cudaMemcpy(hv.data(),device.v,sizeof(float)*size_t(s.nnz),cudaMemcpyDeviceToHost));ck(cudaMemcpy(vv.data(),f.val.p,4ULL*s.nnz,cudaMemcpyDeviceToHost));ck(cudaMemcpy(dd.data(),f.diag.p,4ULL*s.n,cudaMemcpyDeviceToHost));ck(cudaMemcpy(ll.data(),f.l1.p,4ULL*s.n,cudaMemcpyDeviceToHost));*traffic+=8.f*s.nnz+8.f*s.n;
   float err=0;for(int i=0;i<s.n;++i){float z=0,di=0;for(int k=s.r[i];k<s.r[i+1];++k){z+=std::abs(hv[k]);if(s.c[k]==i)di=hv[k];err=std::max(err,std::abs(float(vv[k])-float(hv[k]))/std::max(std::abs(float(float(hv[k]))),1e-30f));}err=std::max(err,std::abs(float(dd[i])-float(di))/std::max(std::abs(float(float(di))),1e-30f));err=std::max(err,std::abs(float(ll[i])-float(z))/std::max(std::abs(float(float(z))),1e-30f));}printf("G4C_PMIS_REFRESH_AUDIT max_relative=%.16g\n",err);fflush(stdout);if(!(err<=2e-7f))throw std::runtime_error("G4C PMIS refresh audit failed");}
 }
 void apply(const float*b,float*x,float scale){int n=rhs->n;RUN(convert_down,n,rhs->p,b,1.f/scale);mg->apply(rhs->p,sol->p);RUN(convert_up,n,x,sol->p,scale);}
};
static std::unique_ptr<PMISSession> pmis_session;
static int pmis_smoother=0,pmis_pmax=8,pmis_terminal=128,pmis_sweeps=1,pmis_interval=0,pmis_refresh_fine=1;
static float pmis_theta=.25f,pmis_omega=.7f,pmis_build_s=0,pmis_refresh_s=0;
static size_t pmis_bytes(){return pmis_session?pmis_session->bytes+2*size_t(pmis_session->rhs->n)*sizeof(float):0;}
#endif
