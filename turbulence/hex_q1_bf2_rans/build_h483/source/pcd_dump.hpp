#include "h472_hook.hpp"
#pragma once
// Reference exporter: actual H4 matrices plus pressure-space convection-diffusion.
void dumpPCD(Persistent&P,Scalar&S,Walls4&W,const Buf<double>&nut,const std::string&out,int order){
 std::filesystem::create_directories(out);auto& m=P.s.m;int n=P.s.N;auto uv=S.vel.get();auto nt=nut.get();Sparse M(n),K(n),F(n),Fmol(n),R(n),MW(n);Vec outmask(n);double nu=P.s.nu;
 for(auto h:m.h){V X[8];for(int i=0;i<8;i++)X[i]=m.x[h[i]];for(int pass=0;pass<2;pass++){int ng=pass?order:3;for(int a=0;a<ng;a++)for(int b=0;b<ng;b++)for(int c=0;c<ng;c++){Q q;if(!geometry(X,{{qp23(ng,a),qp23(ng,b),qp23(ng,c)}},q))throw std::runtime_error("PCD geometry");double weight=q.det*qw23(ng,a)*qw23(ng,b)*qw23(ng,c),v=0;V wind{};for(int i=0;i<8;i++){v+=q.N[i]*nt[h[i]];for(int d=0;d<3;d++)wind[d]+=q.N[i]*uv[h[i]][d];}
#ifndef __CUDACC__
 if(bf2_on){V U[8];for(int i=0;i<8;i++)U[i]=uv[h[i]];bf2_correct(X,q,{{qp23(ng,a),qp23(ng,b),qp23(ng,c)}},h.data(),U,wind,nullptr);}
#endif
for(int i=0;i<8;i++)for(int j=0;j<8;j++){int ii=h[i],jj=h[j];double k=weight*dot(q.grad[i],q.grad[j]),adv=weight*q.N[i]*dot(wind,q.grad[j]);if(!pass){M[ii][jj]+=weight*q.N[i]*q.N[j];K[ii][jj]+=k;F[ii][jj]+=nu*k;Fmol[ii][jj]+=nu*k;}else{F[ii][jj]+=v*k+adv;Fmol[ii][jj]+=adv;}}}}}
 for(auto f:m.f){if(f.tag==2)for(int i:f.nodes)outmask[i]=1;if(f.tag!=1)continue;auto h=m.h[f.owner];V X[8];for(int i=0;i<8;i++)X[i]=m.x[h[i]];for(int a=0;a<3;a++)for(int b=0;b<3;b++){V r{};r[f.axis]=f.sign;r[(f.axis+1)%3]=qp23(3,a);r[(f.axis+2)%3]=qp23(3,b);Q q;geometry(X,r,q);V normal{};for(int d=0;d<3;d++)normal[d]=f.sign*q.I[f.axis][d];double len=sqrt(dot(normal,normal)),weight=q.det*qw23(3,a)*qw23(3,b)*len; // prescribed plug trace, -w.n=1 at inlet
 for(int i=0;i<8;i++)for(int j=0;j<8;j++)R[h[i]][h[j]]+=weight*(-dot(normal,h481_velocity(h481_inlet,q.x,P.s.inletVelocity))/len)*q.N[i]*q.N[j];}}
 auto save=[&](const char*name,const Mat&a){savemat(out+"/"+name+".mtx",a.pat.sparse(a.v.get()),a.pat.m);};save("A",P.A);save("B",P.B);save("G",P.G);save("D",P.D);save("C",P.C);for(auto pair:{std::make_pair("M",&M),{"K",&K},{"F",&F},{"Fmol",&Fmol},{"R",&R}})savemat(out+"/"+pair.first+".mtx",*pair.second,n);
 savevec(out+"/f.txt",P.f.get());savevec(out+"/g.txt",P.g.get());savevec(out+"/x0.txt",P.fields());savevec(out+"/outlet.txt",outmask);savevec(out+"/nut.txt",nt);savevec(out+"/scales.txt",{P.bn0,P.bn1});Vec vnodes(P.u.n);for(int a=0;a<3;a++)for(int i=0;i<n;i++){int j=P.s.ids[a*n+i];if(j>=0)vnodes[j]=i;}savevec(out+"/velocity_nodes.txt",vnodes);
 std::ofstream c(out+"/color.txt");auto ids=P.color.ids->get();for(size_t i=0;i+1<P.color.off.size();i++)for(int j=P.color.off[i];j<P.color.off[i+1];j++)c<<ids[j]<<' '<<i<<'\n';
}
Vec exactPCD(Persistent&P){System h;int nv=P.u.n,np=P.p.n;h.H.resize(nv+np);h.b=P.f.get();auto g=P.g.get();h.b.insert(h.b.end(),g.begin(),g.end());auto add=[&](Mat&a,int r,int c,double s){auto x=a.v.get();for(int i=0;i<a.pat.n;i++)for(int k=a.pat.r[i];k<a.pat.r[i+1];k++)if(x[k]!=0)h.H[r+i][c+a.pat.c[k]]+=s*x[k];};add(P.A,0,0,1);add(P.G,0,nv,1);add(P.D,nv,0,1);add(P.C,nv,nv,-1);return lu(h);}

// Fast exchange for one run (fixed mesh, boundary tags and molecular viscosity).
// Native little-endian int32 CSR indices and FP64 coefficients.
void fastCSR(const std::string&path,int n,int m,const std::vector<int>&row,const std::vector<int>&col,const Vec&v){
 static_assert(sizeof(int)==4 && sizeof(double)==8,"CSR binary layout");
 std::ofstream f(path,std::ios::binary);int header[3]={n,m,(int)col.size()};
 f.write((const char*)header,sizeof(header));f.write((const char*)row.data(),row.size()*sizeof(int));f.write((const char*)col.data(),col.size()*sizeof(int));f.write((const char*)v.data(),v.size()*sizeof(double));if(!f)throw std::runtime_error("CSR write failed");
}
void fastSparse(const std::string&path,const Sparse&a,int m){std::vector<int> r(1,0),c;Vec v;for(auto& row:a){for(auto[j,x]:row)if(x!=0){c.push_back(j);v.push_back(x);}r.push_back(c.size());}fastCSR(path,a.size(),m,r,c,v);}
// Auxiliary momentum operator: same BF2 trial/test basis, direct-QP viscosity,
// vector Laplacian + advective convection, positive inlet mass and wall drag.
// No grad-div, deviatoric cross terms, or inlet viscous Nitsche terms.
void dumpAuxMomentum(Persistent&P,Walls4&W,const Buf<double>&nut,const std::string&out,int order){
 auto&m=P.s.m;int n=P.s.N,nv=P.u.n;auto u=P.u.get();auto nt=nut.get();Sparse a(nv);
 for(int e=0;e<(int)m.h.size();e++){auto h=m.h[e];V X[8];int ids[24];for(int i=0;i<8;i++){X[i]=m.x[h[i]];for(int d=0;d<3;d++)ids[d*8+i]=P.s.ids[d*n+h[i]];}auto&faces=bf2_for(h.data());double local[24][24]{};
 for(int k=0;k<order*order*order;k++){int i=k/(order*order),j=k/order%order,l=k%order;V r{{qp23(order,i),qp23(order,j),qp23(order,l)}};Q q;if(!geometry(X,r,q))throw std::runtime_error("aux geom");BF2Basis b[24];bf2_basis(X,q,r,faces,b);V wind{};double nu=P.s.nu; if(P.directNut34)nu+=P.directNut34[e*order*order*order+k];else for(int t=0;t<8;t++)nu+=q.N[t]*nt[h[t]];for(int t=0;t<24;t++)if(ids[t]>=0)for(int d=0;d<3;d++)wind[d]+=u[ids[t]]*b[t].val[d];double weight=q.det*qw23(order,i)*qw23(order,j)*qw23(order,l);
 for(int t=0;t<24;t++){V adv{};for(int d=0;d<3;d++)for(int z=0;z<3;z++)adv[d]+=wind[z]*b[t].g[d][z];for(int v=0;v<24;v++){double grad=0;for(int d=0;d<3;d++)for(int z=0;z<3;z++)grad+=b[v].g[d][z]*b[t].g[d][z];local[v][t]+=weight*(nu*grad+dot(b[v].val,adv));}}}
 for(int i=0;i<24;i++)if(ids[i]>=0)for(int j=0;j<24;j++)if(ids[j]>=0)a[ids[i]][ids[j]]+=local[i][j];}
 for(auto f:m.f)if(f.tag==1){auto h=m.h[f.owner];V X[8];int ids[24];for(int i=0;i<8;i++){X[i]=m.x[h[i]];for(int d=0;d<3;d++)ids[d*8+i]=P.s.ids[d*n+h[i]];}for(int i=0;i<3;i++)for(int j=0;j<3;j++){V r{};r[f.axis]=f.sign;r[(f.axis+1)%3]=qp23(3,i);r[(f.axis+2)%3]=qp23(3,j);Q q;if(!geometry(X,r,q))throw std::runtime_error("aux inlet geom");V normal=face_area(q,f.axis,f.sign);double w=qw23(3,i)*qw23(3,j)*std::max(0.,-dot(normal,h481_velocity(h481_inlet,q.x,P.s.inletVelocity)));BF2Basis b[24];bf2_basis(X,q,r,bf2_for(h.data()),b);for(int t=0;t<24;t++)if(ids[t]>=0)for(int v=0;v<24;v++)if(ids[v]>=0)a[ids[t]][ids[v]]+=w*dot(b[t].val,b[v].val);}}
 auto state=W.state.get();for(size_t z=0;z<W.host.size();z++){auto f=W.host[z];for(int d=0;d<3;d++)for(int i=0;i<4;i++)for(int k=0;k<3;k++)for(int j=0;j<4;j++){int row=f.ids3[4*d+i],col=f.ids3[4*k+j];if(row>=0&&col>=0)a[row][col]+=state[z].beta*f.mass[4*i+j]*((d==k?1.:0.)-f.normal[d]*f.normal[k]);}}
 fastSparse(out+"/Aaux.csr",a,nv);
}
#include "h470c_hook.hpp"
void dumpPCDFast(Persistent&P,Scalar&S,Walls4&W,const Buf<double>&nut,const std::string&out,int order){
 auto& m=P.s.m;int n=P.s.N;auto uv=S.vel.get();auto nt=nut.get();double nu=P.s.nu;
 static Sparse M(n),K(n),Fmol(n),R(n);static Vec mask(n);static bool first=true;
 static H470CPressure aux(m);int audit=std::getenv("H470C_AUDIT_CALLS")?std::stoi(std::getenv("H470C_AUDIT_CALLS")):3;bool verify=aux.calls<audit;aux.run(m,uv,nt,nu,P.s.inletVelocity,order);
 auto writeAux=[&](const char*name,const Vec&v){h472_matrix(out+"/"+name+".csr",n,n,aux.pat.r,aux.pat.c,v);};
 double rm=0,rk=0,rr=0,rf=0;
 auto save=[&](const char*name,const Mat&a){h472_matrix(out+"/"+name+".csr",a.pat.n,a.pat.m,a.pat.r,a.pat.c,a.v.get());};
 if(first){
 for(auto f:m.f)if(f.tag==2)for(int i:f.nodes)mask[i]=1;
 if(verify){
 for(auto h:m.h){V X[8];for(int i=0;i<8;i++)X[i]=m.x[h[i]];for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){Q q;if(!geometry(X,{{qp23(3,a),qp23(3,b),qp23(3,c)}},q))throw std::runtime_error("PCD geometry");double weight=q.det*qw23(3,a)*qw23(3,b)*qw23(3,c);for(int i=0;i<8;i++)for(int j=0;j<8;j++){int ii=h[i],jj=h[j];double k=weight*dot(q.grad[i],q.grad[j]);M[ii][jj]+=weight*q.N[i]*q.N[j];K[ii][jj]+=k;Fmol[ii][jj]+=nu*k;}}}
 for(auto f:m.f){if(f.tag==2)for(int i:f.nodes)mask[i]=1;if(f.tag!=1)continue;auto h=m.h[f.owner];V X[8];for(int i=0;i<8;i++)X[i]=m.x[h[i]];for(int a=0;a<3;a++)for(int b=0;b<3;b++){V r{};r[f.axis]=f.sign;r[(f.axis+1)%3]=qp23(3,a);r[(f.axis+2)%3]=qp23(3,b);Q q;if(!geometry(X,r,q))throw std::runtime_error("PCD face geometry");V normal{};for(int d=0;d<3;d++)normal[d]=f.sign*q.I[f.axis][d];double len=sqrt(dot(normal,normal)),weight=q.det*qw23(3,a)*qw23(3,b)*len;for(int i=0;i<8;i++)for(int j=0;j<8;j++)R[h[i]][h[j]]+=weight*(-dot(normal,h481_velocity(h481_inlet,q.x,P.s.inletVelocity))/len)*q.N[i]*q.N[j];}}
 rm=aux.compare(aux.M,M);rk=aux.compare(aux.K,K);rr=aux.compare(aux.R,R);}
 save("B",P.B);save("G",P.G);writeAux("M",aux.M);writeAux("K",aux.K);writeAux("R",aux.R);h472_vector(out+"/outlet.txt",mask);
 first=false;}
 if(verify){Sparse F=Fmol;
 for(auto h:m.h){V X[8];for(int i=0;i<8;i++)X[i]=m.x[h[i]];for(int a=0;a<order;a++)for(int b=0;b<order;b++)for(int c=0;c<order;c++){Q q;if(!geometry(X,{{qp23(order,a),qp23(order,b),qp23(order,c)}},q))throw std::runtime_error("PCD geometry");double weight=q.det*qw23(order,a)*qw23(order,b)*qw23(order,c),v=0;V wind{};for(int i=0;i<8;i++){v+=q.N[i]*nt[h[i]];for(int d=0;d<3;d++)wind[d]+=q.N[i]*uv[h[i]][d];}
#ifndef __CUDACC__
 if(bf2_on){V U[8];for(int i=0;i<8;i++)U[i]=uv[h[i]];bf2_correct(X,q,{{qp23(order,a),qp23(order,b),qp23(order,c)}},h.data(),U,wind,nullptr);}
#endif
for(int i=0;i<8;i++)for(int j=0;j<8;j++){double k=weight*dot(q.grad[i],q.grad[j]),adv=weight*q.N[i]*dot(wind,q.grad[j]);F[h[i]][h[j]]+=v*k+adv;}}}
 rf=aux.compare(aux.F,F);}
 std::cout<<"H470C_AUX backend="<<(std::string(std::getenv("H470_BACKEND"))=="cuda"?"cuda":"host")<<" call="<<aux.calls<<" seconds="<<aux.seconds<<" static_builds=1 audit="<<(verify?"on":"off")<<" M_rel="<<rm<<" K_rel="<<rk<<" R_rel="<<rr<<" F_rel="<<rf<<std::endl;
 if(verify&&(!std::isfinite(rm+rk+rr+rf)||std::max({rm,rk,rr,rf})>1e-10))throw std::runtime_error("H470C pressure matrix parity failed");
 if(const char*mode=std::getenv("MOMENTUM_PRECOND");mode&&std::string(mode)=="bf2_laplace")dumpAuxMomentum(P,W,nut,out,order);
 if(std::getenv("H476_DIRECT_MOMENTUM")&&!std::getenv("SUPG_PRECOND_ONLY")){
  using Bind=int(*)(const char*,int,int,int,const int*,const int*,const double*);using Vol=const double*(*)(int);using Wall=const double*(*)();
  static void* vl=dlopen(std::getenv("H470_LIB"),RTLD_NOW|RTLD_LOCAL);static void* wl=dlopen(std::getenv("H471A_LIB"),RTLD_NOW|RTLD_LOCAL);
  if(!vl||!wl)throw std::runtime_error("H476 backend load failed");static auto vol=(Vol)dlsym(vl,"h476_volume_values");static auto wall=(Wall)dlsym(wl,"h476_wall_A");static auto bind=(Bind)dlsym(h472_bridge().lib,"h476_bind_matrix");if(!vol||!wall||!bind)throw std::runtime_error("H476 missing device binding symbols");
  auto direct=[&](const char*key,const Mat&m,const double*v){if(!v||bind(key,m.pat.n,m.pat.m,m.pat.c.size(),m.pat.r.data(),m.pat.c.data(),v))throw std::runtime_error("H476 device matrix binding failed");};direct("A.csr",P.A,wall());direct("D.csr",P.D,vol(1));direct("C.csr",P.C,vol(2));direct("G.csr",P.G,vol(3));
 }else{save("A",P.A);save("D",P.D);save("C",P.C);if(momentum_supg())save("G",P.G);}if(aux.deviceF){auto fn=h472_bridge().deviceF;if(!fn||fn(n,aux.pat.c.size(),aux.pat.r.data(),aux.pat.c.data(),aux.deviceF))throw std::runtime_error("H475 device F binding failed");}else writeAux("F",aux.F);
 if(std::getenv("SUPG_PRECOND_ONLY")){
  if(momentum_supg())throw std::runtime_error("H468 requires physical SUPG off");
  Mat Apre(P.A.pat), Gpre(P.G.pat); Apre.v.copy(P.A.v); Gpre.v.copy(P.G.v); P.err.zero();
  h470_volume(P.cells.n,P.cells.p,P.points.p,P.u.p,nu,Apre.view(),P.D.view(),P.C.view(),Gpre.view(),P.err.p,P.nut34,P.nq34,P.split34,P.directNut34,2);P.checked();
  save("Apre",Apre); std::cout<<"H468_PRECOND_ONLY physical_A_G_unchanged=1"<<std::endl;
 }

 h472_vector(out+"/f.txt",P.f.get());h472_vector(out+"/g.txt",P.g.get());h472_vector(out+"/x0.txt",P.fields());h472_vector(out+"/scales.txt",{P.bn0,P.bn1});
}
