#define H43_LIBRARY
#include "h4.cpp"
#include "h44_fgmres.hpp"
#include "bf2_wall.hpp"
#include "h471b_api.hpp"
#include "h477_shared.hpp"
HX_HD bool h471b_q(const H471BRequest&r,int e,int t,int stride,SQ&d){
 auto c=r.cells[e];V X[8],U[8];double K[8],W[8];
 for(int j=0;j<8;j++){int a=c.node[j];X[j]=r.points[a];U[j]=r.vel[a];K[j]=r.k[a];W[j]=r.w[a];}
 int n=r.p.order,a=t/(n*n),b=t/n%n,f=t%n;V z{{qp23(n,a),qp23(n,b),qp23(n,f)}};Q q;
 if(!geometry(X,z,q))return false;
 d.w=qw23(n,a)*qw23(n,b)*qw23(n,f)*q.det;
 V correction{};double gc[9]{};
 for(int j=r.offsets[e];j<r.offsets[e+1];j++){auto &face=r.bubbles[j];double alpha=0;for(int i=0;i<24;i++)alpha+=face.coeff[i]*U[i%8][i/8];auto jet=bf2_jet(X,q,z,face.axis,face.sign);for(int i=0;i<3;i++){correction[i]+=alpha*face.dir[i]*jet.val;for(int l=0;l<3;l++)gc[3*i+l]+=alpha*face.dir[i]*jet.grad[l];}}
 d.c=evaluate(q,U,K,W,r.p,correction,gc,r.dist[e*stride+t]);for(int i=0;i<8;i++){d.N[i]=q.N[i];d.grad[i]=q.grad[i];}
 return finite23(d.c.diffusion)&&finite23(d.c.reaction)&&finite23(d.c.source)&&d.c.diffusion>0;
}
#ifdef __CUDACC__
__global__ void h471b_assembly(H471BRequest r,int*err,const int*scatter){int e=blockIdx.x,t=threadIdx.x;int stride=r.p.order*r.p.order*r.p.order;if(r.mixed&&r.p.mode!=3&&r.offsets[e]==r.offsets[e+1])r.p.order=2;__shared__ SQ q[27];__shared__ int bad;if(!t)bad=0;__syncthreads();if(t<r.p.order*r.p.order*r.p.order&&!h471b_q(r,e,t,stride,q[t]))atomicExch(&bad,1);__syncthreads();if(bad){if(!t)fail(err);return;}if(t<72)scalar_entry(r.cells[e],q,t,r.p,r.A,r.rhs,err,scatter?scatter+size_t(e)*64:nullptr);}
#else
void h471b_assembly(H471BRequest r,int*err,const int*scatter){int order=r.p.order,stride=order*order*order;for(int e=0;e<r.ne;e++){r.p.order=(r.mixed&&r.p.mode!=3&&r.offsets[e]==r.offsets[e+1])?2:order;SQ q[27];for(int t=0;t<r.p.order*r.p.order*r.p.order;t++)if(!h471b_q(r,e,t,stride,q[t])){fail(err);return;}for(int t=0;t<72;t++)scalar_entry(r.cells[e],q,t,r.p,r.A,r.rhs,err,scatter?scatter+size_t(e)*64:nullptr);}}
#endif
template<class T>std::vector<T> hbvec(const T*p,int n){return n?std::vector<T>(p,p+n):std::vector<T>{};}
template<class T>void hbret(const Buf<T>&b,T*p){auto v=b.get();std::copy(v.begin(),v.end(),p);}
Pattern hbpattern(View a){std::vector<std::vector<int>> v(a.n);for(int i=0;i<a.n;i++)v[i].assign(a.c+a.r[i],a.c+a.r[i+1]);return Pattern(v,a.n);}
struct H471BCache {
 int ne,np,nq;bool built=false,ready=false;Mat A;Coloring colors;Krylov44 solver;
 Buf<Cell>cells;Buf<V>points,vel;Buf<BF2Face>bubbles;Buf<int>off,fixed,err;Buf<int> limited{1};Buf<double>dist,k,w,bc,b,x,base;
 std::unique_ptr<Buf<int>> scatter;
 void build_scatter(const H471BRequest&r){auto t=Clock::now();size_t count=size_t(ne)*64;double cap=std::stod(std::getenv("H474_SCALAR_SCATTER_MIB")?std::getenv("H474_SCALAR_SCATTER_MIB"):"32");bool enabled=cap>0&&count<=2147483647ULL&&count*sizeof(int)<=cap*1048576.;if(enabled){std::vector<int> v(count);for(int e=0;e<ne;e++)for(int k=0;k<64;k++){int z=lookup(r.A,r.cells[e].node[k/8],r.cells[e].node[k%8]);if(z<0)throw std::runtime_error("H474 scalar scatter missing");v[size_t(e)*64+k]=z;}scatter=std::make_unique<Buf<int>>(v);}std::cout<<"H474_SCATTER stage=scalar_scatter_setup enabled="<<enabled<<" entries="<<count<<" retained_MiB="<<(enabled?count*sizeof(int)/1048576.:0.)<<" seconds="<<elapsed(t)<<std::endl;}
 H471BCache(const H471BRequest&r):ne(r.ne),np(r.np),nq(r.p.order*r.p.order*r.p.order),A(hbpattern(r.A),false,true),colors(A.pat),solver(np),cells(hbvec(r.cells,ne)),points(hbvec(r.points,np)),vel(np),bubbles(hbvec(r.bubbles,r.nb)),off(hbvec(r.offsets,ne+1)),fixed(np),err(1),dist(hbvec(r.dist,ne*nq)),k(np),w(np),bc(np),b(np),x(np),base(A.v.n){build_scatter(r);}
 void assembly(H471BRequest r){err.zero();b.zero();
#ifdef __CUDACC__
 h471b_assembly<<<ne,128>>>(r,err.p,scatter?scatter->p:nullptr);check(cudaGetLastError());
#else
 h471b_assembly(r,err.p,scatter?scatter->p:nullptr);
#endif
 if(err.get()[0])throw std::runtime_error("H471B assembly failed");}
 void run(H471BRequest&h){if(h.ne!=ne||h.np!=np||h.p.order*h.p.order*h.p.order!=nq)throw std::runtime_error("H471B mesh changed");
 if(h.operation==1){if(!ready)throw std::runtime_error("H471B solve without assembly");auto field=(const double*)h477_wall_field(h.p.mode);if(field){RUN(scale3,np,x.p,field,1.);}else x.put(hbvec(h.x,np));auto z=solver.solve(A,colors,b,x,h.goal,h.maxit,h.damp);h.its=z.first;h.residual=z.second;hbret(x,h.x);}
 else{auto v=(const V*)h477_wall_field(0);auto kd=(const double*)h477_wall_field(1);auto wd=(const double*)h477_wall_field(2);if(!v)vel.put(hbvec(h.vel,np));if(!kd)k.put(hbvec(h.k,np));if(!wd)w.put(hbvec(h.w,np));bc.put(hbvec(h.bc,np));fixed.put(hbvec(h.fixed,np));auto r=h;r.cells=cells.p;r.points=points.p;r.vel=v?v:vel.p;r.bubbles=bubbles.p;r.offsets=off.p;r.dist=dist.p;r.k=kd?kd:k.p;r.w=wd?wd:w.p;r.A=A.view();r.rhs=b.p;
 if(!built){auto mol=r;mol.p.mode=3;mol.p.split=0;A.v.zero();assembly(mol);base.copy(A.v);built=true;}
 A.v.copy(base);assembly(r);RUN(bc3,np,A.view(),b.p,fixed.p,bc.p);RUN(diag_k,np,A.di.p,A.v.p,A.d.p,err.p);if(err.get()[0])throw std::runtime_error("H471B diagonal failed");hbret(A.v,h.A.v);hbret(A.d,h.diag);hbret(b,h.rhs);ready=true;}
 h.static_builds=int(built);h.retainedMiB=allocated/1048576.;}
};
extern "C" int h471b_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
static std::unique_ptr<H471BCache> h477_scalar_cache;
extern "C" int h471b_run(H471BRequest*r,char*msg,int cap){try{if(!h477_scalar_cache)h477_scalar_cache=std::make_unique<H471BCache>(*r);h477_scalar_cache->run(*r);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}

extern "C" int h477_scalar_accept(int mode,int reciprocal,double ur,int n,double*out){try{auto&c=h477_scalar_cache;auto field=(double*)h477_wall_field(mode);if(!c||!field||c->np!=n||!out||(mode!=1&&mode!=2))return 1;c->err.zero();c->limited.zero();RUN(accept3,n,c->x.p,field,c->fixed.p,c->bc.p,mode==2&&reciprocal,ur,mode==1?1e-12:1e-8,1e4,2.,c->limited.p,c->err.p);if(c->err.get()[0])return 1;RUN(scale3,n,field,c->x.p,1.);hbret(c->x,out);return 0;}catch(...){return 1;}}
