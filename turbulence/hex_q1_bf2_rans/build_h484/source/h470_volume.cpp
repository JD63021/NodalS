#include "h23.cpp"
#include "bf2_wall.hpp"
#include "h470_api.hpp"
#include "h477_shared.hpp"
// Same BF2 polynomial jets and strong residual as H468; no geometry-specific frame.
struct H470BasisData { QuadData d; BF2Basis b[24]; V adv[24],strong[24],stream[24]; };
HX_HD int h473_order(const H470Request&r,int e){return r.mixed&&r.offsets[e]==r.offsets[e+1]?2:r.nq;}
struct H473CGeometry { Q q; double w; };
struct H473CGeoView {const int* offset;const int* jetoffset;const H473CGeometry* q;const BF2Jet* jet;};
HX_HD bool h470_prepare(const H470Request& r,int e,int k,H470BasisData& z,H473CGeoView cache){
 const Cell& cell=r.cells[e]; auto& d=z.d;int ng=h473_order(r,e);
 V X[8];
 if(cache.q){const auto& g=cache.q[cache.offset[e]+k];d.q=g.q;d.w=g.w;d.gn=V{};double nt=0;
  if(r.hasNut)for(int j=0;j<8;j++){nt+=d.q.N[j]*r.nut[cell.node[j]];for(int a=0;a<3;a++)d.gn[a]+=d.q.grad[j][a]*r.nut[cell.node[j]];}
  d.nu=r.nu+nt;d.nd=r.split?nt:d.nu;
 }else{if(!quadrature23(cell,r.points,r.u,k,r.nu,d,r.hasNut?r.nut:nullptr,ng,r.split))return false;for(int i=0;i<8;i++)X[i]=r.points[cell.node[i]];}
 V p{{qp23(ng,k/(ng*ng)),qp23(ng,k/ng%ng),qp23(ng,k%ng)}};
 for(int i=0;i<24;i++){auto& b=z.b[i];b=BF2Basis{};int a=i/8,j=i%8;b.val[a]=d.q.N[j];for(int l=0;l<3;l++){b.g[a][l]=d.q.grad[j][l];for(int m=0;m<3;m++)b.H[a][l][m]=d.q.H[j][l][m];}}
 for(int fi=r.offsets[e];fi<r.offsets[e+1];fi++){const auto& f=r.faces[fi];auto jet=cache.q?cache.jet[cache.jetoffset[e]+k*(r.offsets[e+1]-r.offsets[e])+fi-r.offsets[e]]:bf2_jet(X,d.q,p,f.axis,f.sign);for(int i=0;i<24;i++)if(f.coeff[i]!=0)for(int a=0;a<3;a++){double t=f.coeff[i]*f.dir[a];z.b[i].val[a]+=t*jet.val;for(int l=0;l<3;l++){z.b[i].g[a][l]+=t*jet.grad[l];for(int m=0;m<3;m++)z.b[i].H[a][l][m]+=t*jet.H[l][m];}}}
 d.wind=V{};d.divwind=0;for(int i=0;i<24;i++){auto& b=z.b[i];for(int a=0;a<3;a++)b.div+=b.g[a][a];if(cell.id[i]>=0){double u=r.u[cell.id[i]];for(int a=0;a<3;a++)d.wind[a]+=b.val[a]*u;d.divwind+=b.div*u;}}
 stabilization(d.q,d.wind,d.nu,false,d.tm,d.tc);if(r.hasDirect)d.nd=r.direct[e*r.nq*r.nq*r.nq+k]+(r.split?0:r.nu);
 for(int i=0;i<24;i++){z.stream[i]=V{};z.adv[i]=V{};z.strong[i]=bf2_strong(z.b[i],d.wind,d.nu,d.gn);for(int a=0;a<3;a++){for(int l=0;l<3;l++)z.stream[i][a]+=z.b[i].g[a][l]*d.wind[l];double sk=(r.skew?.5:0.)*d.divwind*z.b[i].val[a];z.adv[i][a]=z.stream[i][a]+sk;z.strong[i][a]+=sk;}}
 return finite23(d.tm)&&finite23(d.tc);
}
HX_HD double h470_entry(const H470Request&r,int e,int k,const H470BasisData& z){
 const auto& d=z.d; const bool wall=r.offsets[e+1]>r.offsets[e];double v=0;
 if(k<576){int i=k/24,j=k%24;if(r.mode!=2)v+=d.nd*bf2_visc(z.b[i],z.b[j])+((wall?r.wallScale:r.bulkScale)*d.tc+(wall?r.wallGamma:r.bulkGamma))*z.b[i].div*z.b[j].div+dot(z.b[i].val,z.adv[j]);if(r.mode!=0)v+=d.tm*r.tauScale*dot(z.stream[i],z.strong[j]);}
 else if(k<768){if(r.mode!=2){int i=(k-576)/24,j=(k-576)%24;v=-d.tm*r.pspgTauScale*dot(d.q.grad[i],z.strong[j]);}}
 else if(k<832){if(r.mode!=2){int i=(k-768)/8,j=(k-768)%8;v=d.tm*r.pspgTauScale*dot(d.q.grad[i],d.q.grad[j]);}}
 else if(r.mode!=0){int i=(k-832)/8,j=(k-832)%8;v=d.tm*r.tauScale*dot(z.stream[i],d.q.grad[j]);}
 return d.w*v;
}
HX_HD void h470_scatter(const H470Request&r,int e,int k,double val,int*err,const int*scatter){
 const auto& cell=r.cells[e];int i,j;View m;
 if(k<576){i=cell.id[k/24];j=cell.id[k%24];m=r.A;}
 else if(k<768){if(r.mode==2)return;i=cell.node[(k-576)/24];j=cell.id[(k-576)%24];m=r.D;}
 else if(k<832){if(r.mode==2)return;i=cell.node[(k-768)/8];j=cell.node[(k-768)%8];m=r.C;}
 else {if(r.mode==0)return;i=cell.id[(k-832)/8];j=cell.node[(k-832)%8];m=r.G;}
 if(i<0||j<0)return;int idx=scatter?scatter[size_t(e)*1024+k]:lookup(m,i,j);if(idx<0||!finite23(val)){fail(err);return;}add_atomic(m.v+idx,val);
}
#ifdef __CUDACC__
__global__ void h470_kernel(H470Request r,int*err,H473CGeoView cache,const int*scatter){int e=blockIdx.x,t=threadIdx.x;if(e>=r.ne)return;__shared__ double raw[(sizeof(H470BasisData)+sizeof(double)-1)/sizeof(double)]; H470BasisData& z=*reinterpret_cast<H470BasisData*>(raw);__shared__ int bad;double sums[8]={};
 int ng=h473_order(r,e);for(int q=0;q<ng*ng*ng;q++){if(t==0)bad=!h470_prepare(r,e,q,z,cache);__syncthreads();if(bad){if(t==0)fail(err);return;}for(int a=0;a<8;a++)sums[a]+=h470_entry(r,e,t+128*a,z);__syncthreads();}
 for(int a=0;a<8;a++)h470_scatter(r,e,t+128*a,sums[a],err,scatter);
}
#else
void h470_kernel(H470Request r,int*err,H473CGeoView cache,const int*scatter){for(int e=0;e<r.ne;e++){double sums[1024]={};H470BasisData z;int ng=h473_order(r,e);for(int q=0;q<ng*ng*ng;q++){if(!h470_prepare(r,e,q,z,cache)){fail(err);return;}for(int k=0;k<1024;k++)sums[k]+=h470_entry(r,e,k,z);}for(int k=0;k<1024;k++)h470_scatter(r,e,k,sums[k],err,scatter);}}
#endif
// Persistent mesh and CSR structure; current hybrid host driver still transfers values.
template<class T> std::vector<T> h470_vec(const T*p,int n){return n?std::vector<T>(p,p+n):std::vector<T>{};}
struct H470Mat{int n;Buf<int> row,col;Buf<double> val;H470Mat(View m):n(m.n),row(h470_vec(m.r,m.n+1)),col(h470_vec(m.c,m.r[m.n])),val(m.r[m.n]){} View view(){return {n,row.p,col.p,val.p};}void upload(View m){val.put(h470_vec(m.v,val.n));}void download(View m){auto x=val.get();std::copy(x.begin(),x.end(),m.v);}};
struct H470Cache{int ne,np,nv,nq;Buf<Cell> cells;Buf<V> points;Buf<int> offsets;Buf<BF2Face> faces;Buf<double> u,nut,direct;H470Mat A,D,C,G;Buf<int> err;
 std::unique_ptr<Buf<int>> geoOffset,jetOffset;std::unique_ptr<Buf<H473CGeometry>> geo;std::unique_ptr<Buf<BF2Jet>> jets;int mixed;
 std::unique_ptr<Buf<int>> scatter;
 void build_scatter(const H470Request&r){auto t=Clock::now();size_t count=size_t(ne)*1024;double cap=std::stod(std::getenv("H474_VOLUME_SCATTER_MIB")?std::getenv("H474_VOLUME_SCATTER_MIB"):"64");bool enabled=cap>0&&count<=2147483647ULL&&count*sizeof(int)<=cap*1048576.;if(enabled){std::vector<int> v(count,-1);for(int e=0;e<ne;e++){const auto&c=r.cells[e];for(int k=0;k<1024;k++){int i,j;View m;if(k<576){i=c.id[k/24];j=c.id[k%24];m=r.A;}else if(k<768){i=c.node[(k-576)/24];j=c.id[(k-576)%24];m=r.D;}else if(k<832){i=c.node[(k-768)/8];j=c.node[(k-768)%8];m=r.C;}else{i=c.id[(k-832)/8];j=c.node[(k-832)%8];m=r.G;}if(i<0||j<0)continue;int z=lookup(m,i,j);if(z<0)throw std::runtime_error("H474 volume scatter missing");v[size_t(e)*1024+k]=z;}}scatter=std::make_unique<Buf<int>>(v);}std::cout<<"H474_SCATTER stage=volume_scatter_setup enabled="<<enabled<<" entries="<<count<<" retained_MiB="<<(enabled?count*sizeof(int)/1048576.:0.)<<" seconds="<<elapsed(t)<<std::endl;}
 H473CGeoView view()const{return geo?H473CGeoView{geoOffset->p,jetOffset->p,geo->p,jets->p}:H473CGeoView{};}
 void build_geometry(const H470Request&r){auto start=Clock::now();size_t nqtot=0,njtot=0;
  for(int e=0;e<ne;e++){int ng=h473_order(r,e),n=ng*ng*ng;nqtot+=n;njtot+=size_t(n)*(r.offsets[e+1]-r.offsets[e]);}
  size_t bytes=nqtot*sizeof(H473CGeometry)+njtot*sizeof(BF2Jet)+2*(size_t(ne)+1)*sizeof(int);const char* env=std::getenv("H473C_GEOM_MIB");double cap=env?std::stod(env):128.;
  bool enabled=cap>0&&double(bytes)<=cap*1048576.&&nqtot<=2147483647ULL&&njtot<=2147483647ULL;
  if(enabled){std::vector<int> off(ne+1),jo(ne+1);std::vector<H473CGeometry> v(nqtot);std::vector<BF2Jet> j(njtot);
   for(int e=0;e<ne;e++){int ng=h473_order(r,e),n=ng*ng*ng,nf=r.offsets[e+1]-r.offsets[e];off[e+1]=off[e]+n;jo[e+1]=jo[e]+n*nf;V X[8];for(int i=0;i<8;i++)X[i]=r.points[r.cells[e].node[i]];
    for(int k=0;k<n;k++){int a=k/(ng*ng),b=k/ng%ng,c=k%ng;V p{{qp23(ng,a),qp23(ng,b),qp23(ng,c)}};auto&g=v[off[e]+k];if(!geometry(X,p,g.q))throw std::runtime_error("H473C bad volume geometry");g.w=qw23(ng,a)*qw23(ng,b)*qw23(ng,c)*g.q.det;for(int i=0;i<nf;i++){const auto&f=r.faces[r.offsets[e]+i];j[jo[e]+k*nf+i]=bf2_jet(X,g.q,p,f.axis,f.sign);}}
   }geoOffset=std::make_unique<Buf<int>>(off);jetOffset=std::make_unique<Buf<int>>(jo);geo=std::make_unique<Buf<H473CGeometry>>(v);jets=std::make_unique<Buf<BF2Jet>>(j);
  }
  std::cout<<"H473C_CACHE stage=volume_geometry_setup enabled="<<enabled<<" builds="<<(enabled?1:0)<<" qpoints="<<nqtot<<" facejets="<<njtot<<" requested_MiB="<<bytes/1048576.<<" retained_MiB="<<(enabled?bytes/1048576.:0.)<<" cap_MiB="<<cap<<" seconds="<<elapsed(start)<<std::endl;
 }
 H470Cache(const H470Request&r):ne(r.ne),np(r.np),nv(r.nv),nq(r.nq),cells(h470_vec(r.cells,r.ne)),points(h470_vec(r.points,r.np)),offsets(h470_vec(r.offsets,r.ne+1)),faces(h470_vec(r.faces,r.nfaces)),u(r.nv),nut(r.np),direct(r.ne*r.nq*r.nq*r.nq),A(r.A),D(r.D),C(r.C),G(r.G),err(1),mixed(r.mixed){build_geometry(r);build_scatter(r);}
 void run(const H470Request&h){if(ne!=h.ne||np!=h.np||nv!=h.nv||nq!=h.nq||mixed!=h.mixed)throw std::runtime_error("H470 mesh change within process");H470Request d=h;d.cells=cells.p;d.points=points.p;d.offsets=offsets.p;d.faces=faces.p;auto flow=h477_flow_values();if(flow)d.u=flow;else{u.put(h470_vec(h.u,nv));d.u=u.p;}if(h.hasNut){auto a=(const double*)h477_wall_field(3);if(a)d.nut=a;else{nut.put(h470_vec(h.nut,np));d.nut=nut.p;}}if(h.hasDirect){auto a=(const double*)h477_wall_field(4);if(a)d.direct=a;else{direct.put(h470_vec(h.direct,direct.n));d.direct=direct.p;}}A.upload(h.A);D.upload(h.D);C.upload(h.C);G.upload(h.G);d.A=A.view();d.D=D.view();d.C=C.view();d.G=G.view();err.zero();
#ifdef __CUDACC__
 h470_kernel<<<ne,128>>>(d,err.p,view(),scatter?scatter->p:nullptr);check(cudaGetLastError());
#else
 h470_kernel(d,err.p,view(),scatter?scatter->p:nullptr);
#endif
 if(err.get()[0])throw std::runtime_error("H470 geometry/scatter/nonfinite failure");A.download(h.A);D.download(h.D);C.download(h.C);G.download(h.G);}
};
extern "C" int h470_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
static std::unique_ptr<H470Cache> h476_volume_cache;
extern "C" const double* h476_volume_values(int block){if(!h476_volume_cache)return nullptr;auto&c=*h476_volume_cache;return block==1?c.D.val.p:block==2?c.C.val.p:block==3?c.G.val.p:nullptr;}
extern "C" int h470_assemble(const H470Request* r,char*msg,int cap){try{if(!h476_volume_cache)h476_volume_cache=std::make_unique<H470Cache>(*r);h476_volume_cache->run(*r);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
