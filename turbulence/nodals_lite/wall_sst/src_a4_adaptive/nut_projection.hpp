#pragma once
// Included inside namespace rn after scalar_profile declaration. Same FP64 SST F2
// and viscosity limiter as scalar mode 2. No velocity value, Hessian, scalar
// gradients, F1, production, reaction, SUPG or CSR matrix are needed.
struct NutRequest {
 int np; const Cell* cells; const V* points;
 const double *u,*k,*tau,*dist; const int* offsets;
 Params p; int light; double *num,*den; int* err;const Geo* geo_cache=nullptr;const Face* face_cache=nullptr;const int* face_cache_offsets=nullptr;
};
RD void nut_element(NutRequest r,int e){
 const Cell c=r.cells[e]; V x[4]; double u[4][3], k[4],tau[4];
 for(int j=0;j<4;j++){
  const int n=c.node[j]; if(n<0||n>=r.np){fail(r.err);return;}
  if(!r.geo_cache)x[j]=r.points[n]; k[j]=r.k[n];tau[j]=r.tau[n];
  for(int d=0;d<3;d++)u[j][d]=r.u[d*r.np+n];
 }
 Geo g;if(r.geo_cache)g=r.geo_cache[e];else if(!geometry(x,g)){fail(r.err);return;}
 double gu0[3][3]={};
 for(int j=0;j<4;j++)for(int d=0;d<3;d++)for(int h=0;h<3;h++)gu0[d][h]+=u[j][d]*g.g[j][h];
 Face f[4]; V amp[4]; int nf=0;
 if(r.p.bf)for(int i=0;i<4;i++)if(c.mask&(1<<i)){
  Face &F=f[nf]; if(r.geo_cache)F=r.face_cache[r.face_cache_offsets[e]+nf];else if(!face_geometry(x,i,F)){fail(r.err);return;}
  double a=0;for(int j=0;j<3;j++)for(int d=0;d<3;d++)a+=u[F.local[j]][d]*F.n[d];a*=-20./27;
  for(int d=0;d<3;d++)amp[nf][d]=a*F.n[d]; ++nf;
 }
 double S20=0;for(int d=0;d<3;d++)for(int h=0;h<3;h++){double z=gu0[d][h]+gu0[h][d];S20+=.5*z*z;}
 double S0=sqrt(S20),num[4]={};
 bool light=(r.light==1||r.light==3)&&!nf;
 int nq=light?4:27,off=r.offsets?r.offsets[e]:27*e;
 if(r.offsets&&r.offsets[e+1]-off!=nq){fail(r.err);return;}
 for(int q=0;q<nq;q++){
  double N[4],wt;if(light)rule_light(q,N,wt);else rule(q,N,wt);wt*=g.vol;
  double K=0,T=0;for(int j=0;j<4;j++){K+=N[j]*k[j];T+=N[j]*tau[j];}
  K=fmax(K,1e-12);T=fmax(T,1e-8);double om=1/T;
  double S=S0;
  if(nf){
   double gu[3][3];for(int d=0;d<3;d++)for(int h=0;h<3;h++)gu[d][h]=gu0[d][h];
   for(int b=0;b<nf;b++){
    int i=f[b].local[0],j=f[b].local[1],l=f[b].local[2];V grad{};
    for(int h=0;h<3;h++){
     grad[h]+=27*N[j]*N[l]*g.g[i][h];grad[h]+=27*N[l]*N[i]*g.g[j][h];grad[h]+=27*N[i]*N[j]*g.g[l][h];
    }
    for(int d=0;d<3;d++)for(int h=0;h<3;h++)gu[d][h]+=amp[b][d]*grad[h];
   }
   double s2=0;for(int d=0;d<3;d++)for(int h=0;h<3;h++){double z=gu[d][h]+gu[h][d];s2+=.5*z*z;}S=sqrt(s2);
  }
  double dist=fmax(r.dist[off+q],1e-8),d2=dist*dist;
  double a11=sqrt(K)/(.09*om*dist),a12=500*r.p.nu/(d2*om);
  double a2=fmin(fmax(2*a11,a12),10.),F2=tanh(a2*a2);
  double nt=.31*K/fmax(.31*om,S*F2);
  if(!std::isfinite(nt)||nt<0){fail(r.err);return;}
  for(int j=0;j<4;j++)num[j]+=wt*N[j]*nt;
 }
 for(int j=0;j<4;j++){
  if(!std::isfinite(num[j])){fail(r.err);return;}
  add(r.num+c.node[j],num[j]);
  // Both existing quadrature rules integrate N_j exactly. Only first call
  // requests the denominator; mesh, quadrature and BF3 mask are fixed per Native.
  if(r.den)add(r.den+c.node[j],g.vol/4);
 }
}
RD void nut10(NutRequest r,int e){
 const Cell c=r.cells[e]; float u[4][3], k[4],tau[4];
 for(int j=0;j<4;j++){
  const int n=c.node[j]; if(n<0||n>=r.np){fail(r.err);return;}
   k[j]=r.k[n];tau[j]=r.tau[n];
  for(int d=0;d<3;d++)u[j][d]=r.u[d*r.np+n];
 }
 const Geo&g=r.geo_cache[e];
 float gu0[3][3]={};
 for(int j=0;j<4;j++)for(int d=0;d<3;d++)for(int h=0;h<3;h++)gu0[d][h]+=u[j][d]*float(g.g[j][h]);
 float S20=0;for(int d=0;d<3;d++)for(int h=0;h<3;h++){float z=gu0[d][h]+gu0[h][d];S20+=.5f*z*z;}
 float S0=sqrtf(S20),num[4]={};
 bool light=(r.light==1||r.light==3);
 int nq=light?4:27,off=r.offsets?r.offsets[e]:27*e;
 if(r.offsets&&r.offsets[e+1]-off!=nq){fail(r.err);return;}
 for(int q=0;q<nq;q++){
  float N[4],wt;rule_light10(q,N,wt);wt*=float(g.vol);
  float K=0,T=0;for(int j=0;j<4;j++){K+=N[j]*k[j];T+=N[j]*tau[j];}
  K=fmaxf(K,1e-12f);T=fmaxf(T,1e-8f);float om=1/T;
  float S=S0;
  float dist=fmaxf(float(r.dist[off+q]),1e-8f),d2=dist*dist;
  float a11=sqrtf(K)/(.09f*om*dist),a12=500*float(r.p.nu)/(d2*om);
  float a2=fminf(fmaxf(2*a11,a12),10.f),F2=tanhf(a2*a2);
  float nt=.31f*K/fmaxf(.31f*om,S*F2);
  if(!std::isfinite(nt)||nt<0){fail(r.err);return;}
  for(int j=0;j<4;j++)num[j]+=wt*N[j]*nt;
 }
 for(int j=0;j<4;j++){
  if(!std::isfinite(num[j])){fail(r.err);return;}
  add(r.num+c.node[j],num[j]);
  // Both existing quadrature rules integrate N_j exactly. Only first call
  // requests the denominator; mesh, quadrature and BF3 mask are fixed per Native.
  if(r.den)add(r.den+c.node[j],g.vol/4);
 }
}
RK void nut10_kernel(int n,NutRequest r){RLOOP(n){if(r.cells[i].mask)nut_element(r,i);else nut10(r,i);}}
RK void nut_kernel(int n,NutRequest r){RLOOP(n)nut_element(r,i);}
void nut_project(int n,int ne,const Cell*c,const V*x,const double*u,const double*k,const double*tau,const double*dist,Params p,int light,const int* offsets,int ndist,double*num,double*den){
 if(n<=0||ne<=0||!c||!x||!u||!k||!tau||!dist||!num||!(p.nu>0))throw std::runtime_error("invalid projection input");
 if(offsets&&(ndist<=0||offsets[0]!=0||offsets[ne]!=ndist))throw std::runtime_error("invalid packed projection distance");
 perf3_check_mesh(n,ne,c,x);auto t=smp::Clock::now();
 Buf<Cell> cells(ne,c);Buf<V> points(n,x);Buf<double> U(3*n,u),K(n,k),T(n,tau),Dist(offsets?ndist:27*ne,dist),Num(n),Den(den?n:0);Buf<int> err(1),Off(offsets?ne+1:0,offsets);
 NutRequest r{n,cells.p,points.p,U.p,K.p,T.p,Dist.p,Off.p,p,light,Num.p,Den.p,err.p};if(perf3_active){r.geo_cache=perf3_cache->geo.p;r.face_cache=perf3_cache->faces.p;r.face_cache_offsets=perf3_cache->offsets.p;}sync();scalar_profile[0]=smp::elapsed(t);t=smp::Clock::now();
 if(p10(4)&&r.geo_cache&&(r.light==1||r.light==3)){RR(nut10_kernel,ne,r);}else{RR(nut_kernel,ne,r);}int bad;err.get(&bad);scalar_profile[1]=smp::elapsed(t);if(bad)throw std::runtime_error("dedicated SST viscosity projection failed");t=smp::Clock::now();Num.get(num);if(den)Den.get(den);scalar_profile[2]=smp::elapsed(t);
}
