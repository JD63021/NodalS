#include "h23.cpp"
#include "bf2_wall.hpp"
#include "h470c_api.hpp"
#include "h477_shared.hpp"
// Independent pressure-space assembly: same projected effective viscosity as H468.
// Static mass/Laplacian/molecular convection-diffusion base and Robin cached.
struct H470CQuad { Q q; V wind; double nut,w; };
struct H473CPressureGeo {double N[8];V grad[8];double w;};
struct H473CPressureView {const int* offset;const H473CPressureGeo* q;};
HX_HD bool h470c_q(const H470CRequest& r,int e,int k,int ng,bool dynamic,H470CQuad& z,H473CPressureView cache){
 const auto& h=r.hex[e]; V X[8];for(int i=0;i<8;i++)X[i]=r.points[h[i]];
 int a=k/(ng*ng),b=k/ng%ng,c=k%ng;V p{{qp23(ng,a),qp23(ng,b),qp23(ng,c)}};
 if(dynamic&&cache.q){const auto&g=cache.q[cache.offset[e]+k];for(int i=0;i<8;i++){z.q.N[i]=g.N[i];z.q.grad[i]=g.grad[i];}z.w=g.w;}else{if(!geometry(X,p,z.q))return false;z.w=z.q.det*qw23(ng,a)*qw23(ng,b)*qw23(ng,c);}z.nut=0;z.wind=V{};
 if(dynamic){for(int i=0;i<8;i++){z.nut+=z.q.N[i]*r.nut[h[i]];for(int d=0;d<3;d++)z.wind[d]+=z.q.N[i]*r.vel[h[i]][d];}
 for(int j=r.offsets[e];j<r.offsets[e+1];j++){const auto& f=r.bubbles[j];double alpha=0;for(int i=0;i<24;i++)alpha+=f.coeff[i]*r.vel[h[i%8]][i/8];double bubble=.5*(1+f.sign*p[f.axis])*(1-p[(f.axis+1)%3]*p[(f.axis+1)%3])*(1-p[(f.axis+2)%3]*p[(f.axis+2)%3]);for(int d=0;d<3;d++)z.wind[d]+=alpha*f.dir[d]*bubble;}}
 return finite23(z.w)&&finite23(z.nut)&&finite23(z.wind[0])&&finite23(z.wind[1])&&finite23(z.wind[2]);
}
HX_HD bool h470c_faceq(const H470CRequest&r,int e,int k,H470CQuad&z){const auto& f=r.inletFaces[e];const auto&h=r.hex[f.owner];V X[8];for(int i=0;i<8;i++)X[i]=r.points[h[i]];V p{};p[f.axis]=f.sign;p[(f.axis+1)%3]=qp23(3,k/3);p[(f.axis+2)%3]=qp23(3,k%3);if(!geometry(X,p,z.q))return false;V normal{};for(int d=0;d<3;d++)normal[d]=f.sign*z.q.I[f.axis][d];double len=sqrt(dot(normal,normal));if(!(len>0))return false;z.w=z.q.det*qw23(3,k/3)*qw23(3,k%3)*len*(-dot(normal,h481_velocity(r.profile,z.q.x,r.inlet))/len);return finite23(z.w);}
HX_HD void h470c_term(const H470CRequest&r,const H470CQuad&z,int t,int mode,double& m,double& k,double& f){int i=t/8,j=t%8;if(mode==2){m+=z.w*z.q.N[i]*z.q.N[j];return;}double a=z.w*dot(z.q.grad[i],z.q.grad[j]);if(mode==0){m+=z.w*z.q.N[i]*z.q.N[j];k+=a;f+=r.nu*a;}else f+=z.nut*a+z.w*z.q.N[i]*dot(z.wind,z.q.grad[j]);}
HX_HD void h470c_write(const H470CRequest&r,int e,int t,int mode,double m,double k,double f,int*err,const int*scatter){int owner=mode==2?r.inletFaces[e].owner:e;const auto&h=r.hex[owner];int idx=scatter?scatter[size_t(owner)*64+t]:lookup({r.np,r.row,r.col,r.F},h[t/8],h[t%8]);if(idx<0||!finite23(m)||!finite23(k)||!finite23(f)){fail(err);return;}if(mode==0){add_atomic(r.M+idx,m);add_atomic(r.K+idx,k);add_atomic(r.F+idx,f);}else if(mode==1)add_atomic(r.F+idx,f);else add_atomic(r.R+idx,m);}
#ifdef __CUDACC__
__global__ void h470c_kernel(H470CRequest r,int mode,int*err,H473CPressureView cache,const int*scatter){int e=blockIdx.x,t=threadIdx.x;__shared__ double raw[(sizeof(H470CQuad)+sizeof(double)-1)/sizeof(double)];H470CQuad&z=*reinterpret_cast<H470CQuad*>(raw);__shared__ int bad;double m=0,k=0,f=0;int ng=mode==1?(r.mixed&&r.offsets[e]==r.offsets[e+1]?2:r.order):3,nq=mode==2?9:ng*ng*ng;for(int q=0;q<nq;q++){if(!t)bad=!(mode==2?h470c_faceq(r,e,q,z):h470c_q(r,e,q,ng,mode==1,z,cache));__syncthreads();if(bad){if(!t)fail(err);return;}h470c_term(r,z,t,mode,m,k,f);__syncthreads();}h470c_write(r,e,t,mode,m,k,f,err,scatter);}
#else
void h470c_kernel(H470CRequest r,int mode,int*err,H473CPressureView cache,const int*scatter){for(int e=0;e<(mode==2?r.nf:r.ne);e++){int ng=mode==1?(r.mixed&&r.offsets[e]==r.offsets[e+1]?2:r.order):3,nq=mode==2?9:ng*ng*ng;double m[64]{},k[64]{},f[64]{};H470CQuad z;for(int q=0;q<nq;q++){if(!(mode==2?h470c_faceq(r,e,q,z):h470c_q(r,e,q,ng,mode==1,z,cache))){fail(err);return;}for(int t=0;t<64;t++)h470c_term(r,z,t,mode,m[t],k[t],f[t]);}for(int t=0;t<64;t++)h470c_write(r,e,t,mode,m[t],k[t],f[t],err,scatter);}}
#endif
template<class T>std::vector<T> h470c_vec(const T*p,int n){return n?std::vector<T>(p,p+n):std::vector<T>{};}
struct H470CCache{int ne,np,nf,nb,nnz,order;double nu;V inlet;Buf<Hex> hex;Buf<V> points,vel;Buf<Face> faces;Buf<int> offsets,row,col,err;Buf<BF2Face>bubbles;Buf<double> nut,M,K,R,Fmol,F;bool ready=false;int mixed;std::unique_ptr<Buf<int>> geoOffset;std::unique_ptr<Buf<H473CPressureGeo>> geo;
 std::unique_ptr<Buf<int>> scatter;
 void build_scatter(const H470CRequest&r){auto t=Clock::now();size_t count=size_t(ne)*64;double cap=std::stod(std::getenv("H474_PRESSURE_SCATTER_MIB")?std::getenv("H474_PRESSURE_SCATTER_MIB"):"32");bool enabled=cap>0&&count<=2147483647ULL&&count*sizeof(int)<=cap*1048576.;if(enabled){std::vector<int> v(count);View m{r.np,r.row,r.col,r.F};for(int e=0;e<ne;e++)for(int k=0;k<64;k++){int z=lookup(m,r.hex[e][k/8],r.hex[e][k%8]);if(z<0)throw std::runtime_error("H474 pressure scatter missing");v[size_t(e)*64+k]=z;}scatter=std::make_unique<Buf<int>>(v);}std::cout<<"H474_SCATTER stage=pressure_scatter_setup enabled="<<enabled<<" entries="<<count<<" retained_MiB="<<(enabled?count*sizeof(int)/1048576.:0.)<<" seconds="<<elapsed(t)<<std::endl;}
 H473CPressureView view()const{return geo?H473CPressureView{geoOffset->p,geo->p}:H473CPressureView{};}
 void build_geometry(const H470CRequest&r){auto start=Clock::now();size_t total=0;for(int e=0;e<ne;e++){int ng=r.mixed&&r.offsets[e]==r.offsets[e+1]?2:r.order;total+=ng*ng*ng;}size_t bytes=total*sizeof(H473CPressureGeo)+(size_t(ne)+1)*sizeof(int);const char* env=std::getenv("H473C_AUX_MIB");double cap=env?std::stod(env):32.;bool enabled=cap>0&&double(bytes)<=cap*1048576.&&total<=2147483647ULL;
 if(enabled){std::vector<int> off(ne+1);std::vector<H473CPressureGeo> v(total);for(int e=0;e<ne;e++){int ng=r.mixed&&r.offsets[e]==r.offsets[e+1]?2:r.order,n=ng*ng*ng;off[e+1]=off[e]+n;V X[8];for(int i=0;i<8;i++)X[i]=r.points[r.hex[e][i]];for(int k=0;k<n;k++){int a=k/(ng*ng),b=k/ng%ng,c=k%ng;Q q;if(!geometry(X,{{qp23(ng,a),qp23(ng,b),qp23(ng,c)}},q))throw std::runtime_error("H473C bad pressure geometry");auto&g=v[off[e]+k];g.w=q.det*qw23(ng,a)*qw23(ng,b)*qw23(ng,c);for(int i=0;i<8;i++){g.N[i]=q.N[i];g.grad[i]=q.grad[i];}}}geoOffset=std::make_unique<Buf<int>>(off);geo=std::make_unique<Buf<H473CPressureGeo>>(v);}
 std::cout<<"H473C_CACHE stage=pressure_geometry_setup enabled="<<enabled<<" builds="<<(enabled?1:0)<<" qpoints="<<total<<" requested_MiB="<<bytes/1048576.<<" retained_MiB="<<(enabled?bytes/1048576.:0.)<<" cap_MiB="<<cap<<" seconds="<<elapsed(start)<<std::endl;
 }
 H470CCache(const H470CRequest&r):ne(r.ne),np(r.np),nf(r.nf),nb(r.nb),nnz(r.nnz),order(r.order),nu(r.nu),inlet(r.inlet),hex(h470c_vec(r.hex,ne)),points(h470c_vec(r.points,np)),vel(np),faces(h470c_vec(r.inletFaces,nf)),offsets(h470c_vec(r.offsets,ne+1)),row(h470c_vec(r.row,np+1)),col(h470c_vec(r.col,nnz)),err(1),bubbles(h470c_vec(r.bubbles,nb)),nut(np),M(nnz),K(nnz),R(nnz),Fmol(nnz),F(nnz),mixed(r.mixed){build_geometry(r);build_scatter(r);}
 void launch(H470CRequest r,int mode){int n=mode==2?nf:ne;if(!n)return;
#ifdef __CUDACC__
 h470c_kernel<<<n,64>>>(r,mode,err.p,view(),scatter?scatter->p:nullptr);check(cudaGetLastError());
#else
 h470c_kernel(r,mode,err.p,view(),scatter?scatter->p:nullptr);
#endif
 }
 void run(const H470CRequest&h){if(ne!=h.ne||np!=h.np||nf!=h.nf||nb!=h.nb||nnz!=h.nnz||order!=h.order||nu!=h.nu||mixed!=h.mixed)throw std::runtime_error("H470C fixed mesh/order/nu changed");H470CRequest r=h;r.hex=hex.p;r.points=points.p;r.inletFaces=faces.p;r.offsets=offsets.p;r.row=row.p;r.col=col.p;r.bubbles=bubbles.p;r.vel=vel.p;r.nut=nut.p;r.M=M.p;r.K=K.p;r.R=R.p;err.zero();if(!ready){M.zero();K.zero();R.zero();Fmol.zero();r.F=Fmol.p;launch(r,0);launch(r,2);if(err.get()[0])throw std::runtime_error("H470C static assembly failed");auto m=M.get(),k=K.get(),rb=R.get();{double actual=0,expected=0;for(double v:rb)actual+=v;for(int e=0;e<h.nf;e++)for(int j=0;j<9;j++){H470CQuad z;if(!h470c_faceq(h,e,j,z))throw std::runtime_error("H496 host Robin quadrature failed");expected+=z.w;}std::cout<<"H496_PCD_ROBIN assembled_flux="<<actual<<" host_flux="<<expected<<" relative_error="<<fabs(actual-expected)/expected<<std::endl;if(!(expected>0)||fabs(actual-expected)>1e-9*expected)throw std::runtime_error("H496 PCD Robin flux mismatch");}std::copy(m.begin(),m.end(),h.M);std::copy(k.begin(),k.end(),h.K);std::copy(rb.begin(),rb.end(),h.R);ready=true;}auto v=(const V*)h477_wall_field(0);auto nt=(const double*)h477_wall_field(3);if(v)r.vel=v;else vel.put(h470c_vec(h.vel,np));if(nt)r.nut=nt;else nut.put(h470c_vec(h.nut,np));F.copy(Fmol);r.F=F.p;launch(r,1);if(err.get()[0])throw std::runtime_error("H470C dynamic assembly failed");if(h.F){auto f=F.get();std::copy(f.begin(),f.end(),h.F);}}
};
extern "C" int h470c_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
static std::unique_ptr<H470CCache> h475_aux_cache;
extern "C" const double* h475_f_values(){return h475_aux_cache?h475_aux_cache->F.p:nullptr;}
extern "C" int h470c_assemble(const H470CRequest*r,char*msg,int cap){try{if(!h475_aux_cache)h475_aux_cache=std::make_unique<H470CCache>(*r);h475_aux_cache->run(*r);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
