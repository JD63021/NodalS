#define H23_LIBRARY
#include "h23.cpp"
#include "h3_scalar.hpp"
using namespace h3;
#ifndef __CUDACC__
#include "general_geometry.hpp"
#endif
struct SQ{double N[8];V grad[8];Coeff c;double w;};
HX_HD bool scalar_q(const Cell&e,const V*points,const V*vel,const double*K,const double*W,int t,Params p,SQ&d){V X[8],U[8];double k[8],w[8];for(int i=0;i<8;i++){int n=e.node[i];X[i]=points[n];U[i]=vel[n];k[i]=K[n];w[i]=W[n];}Q q;int n=p.order,a=t/(n*n),b=t/n%n,c=t%n;if(!geometry(X,{{qp23(n,a),qp23(n,b),qp23(n,c)}},q))return false;d.w=qw23(n,a)*qw23(n,b)*qw23(n,c)*q.det;
#ifndef __CUDACC__
 V correction{};double gc[9]{};bf2_correct(X,q,{{qp23(n,a),qp23(n,b),qp23(n,c)}},e.node,U,correction,gc);d.c=evaluate(q,U,k,w,p,correction,gc,wall_distance_at(e.node,n,t));
#else
 d.c=evaluate(q,U,k,w,p);
#endif
for(int i=0;i<8;i++){d.N[i]=q.N[i];d.grad[i]=q.grad[i];}return finite23(d.c.diffusion)&&finite23(d.c.reaction)&&finite23(d.c.source)&&d.c.diffusion>0;}
HX_HD void scalar_entry(const Cell&e,const SQ*d,int z,Params p,View A,double*rhs,int*err,const int*scatter=nullptr){int i=z/8,j=z%8;double v=0;if(z<64){for(int t=0;t<p.order*p.order*p.order;t++){auto&q=d[t];double r=q.c.reaction*q.N[i]*q.N[j];if(p.mode==2&&p.reciprocal&&p.lump)r=i==j?q.c.reaction*q.N[i]:0;v+=q.w*((q.c.diffusion-(p.split?p.nu:0))*dot(q.grad[i],q.grad[j])+q.N[i]*dot(q.c.wind,q.grad[j])+r);}int k=scatter?scatter[z]:lookup(A,e.node[i],e.node[j]);if(k<0){fail(err);return;}add_atomic(A.v+k,v);}else{i=z-64;for(int t=0;t<p.order*p.order*p.order;t++)v+=d[t].w*d[t].N[i]*d[t].c.source;add_atomic(rhs+e.node[i],v);}}
#ifdef __CUDACC__
__global__ void scalar_assembly(int n,const Cell*e,const V*x,const V*u,const double*k,const double*w,Params p,View A,double*b,int*err){int j=blockIdx.x,t=threadIdx.x;__shared__ SQ q[27];__shared__ int bad;if(!t)bad=0;__syncthreads();if(t<p.order*p.order*p.order&&!scalar_q(e[j],x,u,k,w,t,p,q[t]))atomicExch(&bad,1);__syncthreads();if(bad){if(!t)fail(err);return;}if(t<72)scalar_entry(e[j],q,t,p,A,b,err);}
#else
void scalar_assembly(int n,const Cell*e,const V*x,const V*u,const double*k,const double*w,Params p,View A,double*b,int*err){for(int j=0;j<n;j++){SQ q[27];for(int t=0;t<p.order*p.order*p.order;t++)if(!scalar_q(e[j],x,u,k,w,t,p,q[t])){fail(err);return;}for(int z=0;z<72;z++)scalar_entry(e[j],q,z,p,A,b,err);}}
#endif
KERNEL void bc3(int n,View A,double*b,const int*fixed,const double*values){IDX {if(fixed[i]){for(int j=A.r[i];j<A.r[i+1];j++)A.v[j]=A.c[j]==i?1:0;b[i]=values[i];}else{for(int j=A.r[i];j<A.r[i+1];j++)if(fixed[A.c[j]]){b[i]-=A.v[j]*values[A.c[j]];A.v[j]=0;}}}}
KERNEL void scale3(int n,double*y,const double*x,double a){IDX {y[i]=a*x[i];}}
KERNEL void dot3(int n,const double*x,const double*y,double*out){
#ifdef __CUDA_ARCH__
 __shared__ double sh[128];int i=blockIdx.x*blockDim.x+threadIdx.x,t=threadIdx.x;sh[t]=i<n?x[i]*y[i]:0;__syncthreads();for(int k=64;k;k/=2){if(t<k)sh[t]+=sh[t+k];__syncthreads();}if(!t)atomicAdd(out,sh[0]);
#else
 for(int i=0;i<n;i++)*out+=x[i]*y[i];
#endif
}
double inner3(const Buf<double>&x,const Buf<double>&y,Buf<double>&sum){sum.zero();RUN(dot3,x.n,x.p,y.p,sum.p);return sum.get()[0];}
KERNEL void accept3(int n,double*x,const double*old,const int*fixed,const double*bc,int tau,double relax,double lo,double hi,double step,int*limited,int*err){IDX {if(!finite23(x[i])||!finite23(old[i])){fail(err);}else if(fixed[i]){x[i]=bc[i];}else{double v=old[i]+relax*(x[i]-old[i]);if(tau)v=nodals::tau::bounded_update(v,old[i],lo,hi,step).value;else v=fmax(v,lo);if(v!=old[i]+relax*(x[i]-old[i])){
#ifdef __CUDA_ARCH__
 atomicAdd(limited,1);
#else
 ++*limited;
#endif
 }x[i]=v;}}}
// Fixed symmetric structural graph; one shared scalar matrix and FGMRES workspace.
Pattern scalar_pattern(const Mesh&m){std::vector<std::vector<int>>adj(m.x.size());for(auto h:m.h)for(int i:h)for(int j:h)adj[i].push_back(j);for(auto&v:adj){std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());}return Pattern(adj,m.x.size());}
std::vector<Cell> scalar_cells(const Mesh&m){std::vector<Cell>v(m.h.size());for(size_t i=0;i<v.size();i++)for(int j=0;j<8;j++)v[i].node[j]=m.h[i][j];return v;}
struct Scalar{Mat A;Coloring colors;Buf<Cell>cells;Buf<V>points,vel;Buf<double>K,W,b,x,old,r,tmp,sum,bc;Buf<int>fixed,err,limited;std::vector<std::unique_ptr<Buf<double>>>Vv,Z;int restart=12;
 Scalar(const Mesh&m,const std::vector<V>&u,const Vec&k,const Vec&w,bool krylov=true):A(scalar_pattern(m),false,true),colors(A.pat),cells(scalar_cells(m)),points(m.x),vel(u),K(k),W(w),b(k.size()),x(k.size()),old(k.size()),r(k.size()),tmp(k.size()),sum(1),bc(k.size()),fixed(k.size()),err(1),limited(1){if(krylov)for(int i=0;i<=restart;i++){Vv.emplace_back(new Buf<double>(k.size()));if(i<restart)Z.emplace_back(new Buf<double>(k.size()));}}
 void assemble(Params p,const std::vector<int>&mask,const Vec&values,bool raw=false){fixed.put(mask);bc.put(values);assembleDevice(p,raw);}
 void assembleDevice(Params p,bool raw=false,const Buf<double>*base=nullptr){if(base)A.v.copy(*base);else A.v.zero();b.zero();err.zero();
#ifdef __CUDACC__
 scalar_assembly<<<cells.n,128>>>(cells.n,cells.p,points.p,vel.p,K.p,W.p,p,A.view(),b.p,err.p);check(cudaGetLastError());
#else
 scalar_assembly(cells.n,cells.p,points.p,vel.p,K.p,W.p,p,A.view(),b.p,err.p);
#endif
 if(err.get()[0]){throw std::runtime_error("scalar assembly failed");}if(raw)return;RUN(bc3,x.n,A.view(),b.p,fixed.p,bc.p);RUN(diag_k,A.pat.n,A.di.p,A.v.p,A.d.p,err.p);if(err.get()[0])throw std::runtime_error("scalar diagonal failed");}
 double residual(){r.copy(b);mv(A,x,r,-1,1);return norm(r,sum);}
 std::pair<int,double> solve(double tol,int maxit){double bn=fmax(norm(b,sum),1e-30);int its=0;double res=residual();while(res/bn>tol&&its<maxit){RUN(scale3,x.n,Vv[0]->p,r.p,1/res);double H[13][12]={},cs[12]={},sn[12]={},g[13]={};g[0]=res;int m=0;for(int j=0;j<restart&&its<maxit;j++){Z[j]->zero();sweep(A,colors,*Vv[j],*Z[j],false);sweep(A,colors,*Vv[j],*Z[j],true);mv(A,*Z[j],tmp);for(int i=0;i<=j;i++){H[i][j]=inner3(tmp,*Vv[i],sum);RUN(axpy23_k,x.n,tmp.p,Vv[i]->p,-H[i][j]);}H[j+1][j]=norm(tmp,sum);if(H[j+1][j]>1e-30)RUN(scale3,x.n,Vv[j+1]->p,tmp.p,1/H[j+1][j]);for(int i=0;i<j;i++){double a=H[i][j],d=H[i+1][j];H[i][j]=cs[i]*a+sn[i]*d;H[i+1][j]=-sn[i]*a+cs[i]*d;}double h=hypot(H[j][j],H[j+1][j]);if(!(h>1e-30))throw std::runtime_error("FGMRES breakdown");cs[j]=H[j][j]/h;sn[j]=H[j+1][j]/h;H[j][j]=h;H[j+1][j]=0;g[j+1]=-sn[j]*g[j];g[j]*=cs[j];its++;m=j+1;if(fabs(g[j+1])/bn<=tol)break;}double y[12]={};for(int i=m-1;i>=0;i--){y[i]=g[i];for(int j=i+1;j<m;j++)y[i]-=H[i][j]*y[j];y[i]/=H[i][i];}for(int j=0;j<m;j++)RUN(axpy23_k,x.n,x.p,Z[j]->p,y[j]);res=residual();if(!std::isfinite(res))throw std::runtime_error("nonfinite residual");}return {its,res/bn};}
};
#ifndef H34_LIBRARY
int main(int argc,char**argv){try{std::cout<<std::setprecision(12);if(argc!=3)throw std::runtime_error("usage: mesh outdir");Mesh m=read_mesh(argv[1]);int n=m.x.size();std::filesystem::create_directories(argv[2]);std::string out=argv[2];std::vector<V>u(n);Vec k(n),omega(n),tau(n),exact(n);std::vector<int>all(n),in(n),iw(n);for(auto f:m.f)for(int i:f.nodes){all[i]=1;if(f.tag==1)in[i]=iw[i]=1;if(f.tag==3)iw[i]=1;}for(int i=0;i<n;i++){auto a=m.x[i];double r2=a[0]*a[0]+a[1]*a[1];u[i]={{0,0,2*fmax(0.,1-4*r2)}};k[i]=.004*(1+.3*a[2]/8);omega[i]=2+.4*a[2]/8+2*r2;tau[i]=1/omega[i];exact[i]=2+.1*a[0]+.2*a[1]+.3*a[2];}
 Scalar S(m,u,k,tau);size_t nalloc=allocations;Params p;S.assemble(p,all,exact);S.x.put(exact);double mms=S.residual()/norm(S.b,S.sum);S.x.zero();auto sol=S.solve(1e-11,400);double e=0;auto y=S.x.get();for(int i=0;i<n;i++)e=fmax(e,fabs(y[i]-exact[i]));std::cout<<"H3_SCALAR_MMS rel="<<mms<<" iterations="<<sol.first<<" residual="<<sol.second<<" errorInf="<<e<<"\n";if(mms>1e-12||sol.second>1e-11||e>1e-7)throw std::runtime_error("MMS failed");
 // Frozen turbulence equation tests: prescribed inlet k and inlet/wall omega, natural k wall/outlet.
 // No wall law or flow feedback at this milestone. Inputs deliberately positive and moderate.
 for(int rec=0;rec<=1;rec++){p.reciprocal=rec;p.mode=1;S.K.put(k);S.W.put(rec?tau:omega);S.assemble(p,in,k);S.x.put(k);auto checksolve=[&](const char*label,const Vec&initial){S.x.put(initial);auto r=S.solve(1e-10,400);auto yy=S.x.get();System ref;ref.H=S.A.pat.sparse(S.A.v.get());ref.b=S.b.get();auto yd=lu(ref);double ed=0,nd=0;for(int i=0;i<n;i++){ed+=pow(yy[i]-yd[i],2);nd+=yd[i]*yd[i];}double luerr=sqrt(ed/fmax(nd,1e-60));if(luerr>1e-7)throw std::runtime_error("scalar LU parity failed");double mn=*std::min_element(yy.begin(),yy.end()),mx=*std::max_element(yy.begin(),yy.end());std::cout<<"H3_FROZEN "<<label<<" rec="<<rec<<" iterations="<<r.first<<" rel="<<r.second<<" LUrel="<<luerr<<" min="<<mn<<" max="<<mx<<"\n";if(r.second>1e-10||!std::isfinite(mn)||!std::isfinite(mx))throw std::runtime_error("scalar solve failed");savevec(out+"/"+label+std::to_string(rec)+".txt",yy);return yy;};auto ksol=checksolve("k",k);(void)ksol;
 p.mode=2;Vec w=rec?tau:omega;
 // Lumped versus consistent reaction row sums before boundary elimination, with no fixed rows.
 if(rec){std::vector<int>none(n);p.lump=0;S.assemble(p,none,w,true);auto a=S.A.v.get();p.lump=1;S.assemble(p,none,w,true);auto b=S.A.v.get();double diff=0,den=0;for(int i=0;i<n;i++){double s=0,t=0;for(int j=S.A.pat.r[i];j<S.A.pat.r[i+1];j++){s+=a[j];t+=b[j];}diff+=pow(s-t,2);den+=s*s;}double er=sqrt(diff/fmax(den,1e-60));std::cout<<"H3_LUMP_ROW_SUM rel="<<er<<"\n";if(er>1e-11)throw std::runtime_error("reaction lump row sum failed");}
 S.assemble(p,iw,w);auto ws=checksolve(rec?"tau":"omega",w);S.old.put(w);S.limited.zero();S.err.zero();RUN(accept3,n,S.x.p,S.old.p,S.fixed.p,S.bc.p,rec,.7,rec?1e-4:1e-8,rec?1e4:1e8,2.,S.limited.p,S.err.p);auto z=S.x.get();double bcerr=0;for(int i=0;i<n;i++){if(iw[i])bcerr=fmax(bcerr,fabs(z[i]-w[i]));if(!(z[i]>0&&std::isfinite(z[i])))throw std::runtime_error("nonpositive accepted state");if(rec&&!iw[i]&&(z[i]<w[i]/2-1e-13||z[i]>2*w[i]+1e-13))throw std::runtime_error("bounded update violation");}if(bcerr>1e-14||S.err.get()[0])throw std::runtime_error("boundary or update failed");std::cout<<"H3_ACCEPT rec="<<rec<<" limited="<<S.limited.get()[0]<<" bcError="<<bcerr<<" acceptedRel="<<S.residual()/norm(S.b,S.sum)<<"\n";savevec(out+"/accepted"+std::to_string(rec)+".txt",z);}
 // A nonzero viscosity gradient contributes even when physical velocity is affine.
 // independent analytic check for u=(x,2y,3z), nu=1+x+2y+3z: stress diagonal=(-2,0,2)*nu.
 V X[8];for(int i=0;i<8;i++)X[i]=m.x[m.h[0][i]];Q q;if(!geometry(X,{{.2,-.1,.3}},q))throw std::runtime_error("geometry");V gn={{1,2,3}},v{};for(int j=0;j<8;j++)for(int a=0;a<3;a++)for(int b=0;b<3;b++)v[a]+=(b+1)*X[j][b]*strong_viscous(q,j,a,b,1+dot(gn,q.x),gn);double err=fmax(fabs(v[0]+2),fmax(fabs(v[1]),fabs(v[2]-6)));std::cout<<"H3_VARIABLE_VISCOSITY_LOCAL errorInf="<<err<<"\n";if(err>1e-10)throw std::runtime_error("strong viscous residual failed");std::cout<<"H3_SCALAR PASS nodes="<<n<<" hex="<<m.h.size()<<" retainedMiB="<<allocated/1048576.<<" allocationsAfterSetup="<<allocations-nalloc<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

#endif
