#pragma once
#include <cmath>
#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif
namespace tet {
struct V { double x[3]; HD double& operator[](int i){return x[i];} HD double operator[](int i)const{return x[i];} };
HD double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
HD V sub(V a,V b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
HD V cross(V a,V b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
// formulation bits: 1 legacy metric; 2 additive algebraic rates; 4 legacy quadrature
constexpr int LEGACY_METRIC=1, ALGEBRAIC_TAU=2, LEGACY_QUADRATURE=4;
struct Geo {V g[4]; double metric[3][3], m2,g2,vol;};
HD bool geometry(const V* x,Geo& q,int mode=0){V a=sub(x[1],x[0]),b=sub(x[2],x[0]),c=sub(x[3],x[0]); V r[3]={cross(b,c),cross(c,a),cross(a,b)};double d=dot(a,r[0]);if(!(d>0)||!std::isfinite(d))return false;q={};q.vol=d/6;for(int i=0;i<3;i++)for(int j=0;j<3;j++){q.g[i+1][j]=r[i][j]/d;q.g[0][j]-=q.g[i+1][j];}if(mode&LEGACY_METRIC){q.g2=dot(q.g[0],q.g[0]);for(int i=0;i<3;i++)for(int j=0;j<3;j++){for(int k=1;k<4;k++)q.metric[i][j]+=q.g[k][i]*q.g[k][j];q.m2+=q.metric[i][j]*q.metric[i][j];}}else{for(int k=0;k<4;k++)q.g2+=.25*dot(q.g[k],q.g[k]);for(int i=0;i<3;i++)for(int j=0;j<3;j++){for(int k=0;k<4;k++)q.metric[i][j]+=.75*q.g[k][i]*q.g[k][j];q.m2+=q.metric[i][j]*q.metric[i][j];}}return q.g2>0&&std::isfinite(q.m2);}
struct Face {int local[3]; V n; double area,y;};
HD bool face_geometry(const V* x,int opposite,Face& f){int k=0;for(int i=0;i<4;i++)if(i!=opposite)f.local[k++]=i; V a=x[f.local[0]],b=x[f.local[1]],c=x[f.local[2]];V cr=cross(sub(b,a),sub(c,a));double l=sqrt(dot(cr,cr));if(!(l>0))return false;f.area=l/2;double s=dot(cr,sub(x[opposite],a))>0?-1:1;for(int j=0;j<3;j++)f.n[j]=s*cr[j]/l;f.y=-dot(f.n,sub(x[opposite],a))/4;return f.y>0;}
struct Basis {V v;double g[3][3];double div; V viscstrong;};
HD void basis(const Geo& q,const Face* faces,int nf,const double* N,Basis* b){for(int i=0;i<12;i++){b[i]={};int a=i/4,j=i%4;b[i].v[a]=N[j];for(int d=0;d<3;d++)b[i].g[a][d]=q.g[j][d];}
 for(int f=0;f<nf;f++){auto F=faces[f];int i=F.local[0],j=F.local[1],k=F.local[2];int ids[3]={i,j,k};double val=27*N[i]*N[j]*N[k];V grad{};double H[3][3]{};for(int a=0;a<3;a++){int p=ids[a],r=ids[(a+1)%3],s=ids[(a+2)%3];for(int d=0;d<3;d++){grad[d]+=27*N[r]*N[s]*q.g[p][d];for(int e=0;e<3;e++)H[d][e]+=27*N[p]*(q.g[r][d]*q.g[s][e]+q.g[s][d]*q.g[r][e]);}}double lap=H[0][0]+H[1][1]+H[2][2];for(int a=0;a<3;a++)for(int t=0;t<3;t++){auto& B=b[4*a+ids[t]];double coeff=-20./27*F.n[a];for(int d=0;d<3;d++){double v=coeff*F.n[d];B.v[d]+=v*val;B.viscstrong[d]+=v*lap;for(int e=0;e<3;e++){B.g[d][e]+=v*grad[e];B.viscstrong[e]+=v*H[e][d]/3;}}}}
 for(int i=0;i<12;i++)for(int a=0;a<3;a++)b[i].div+=b[i].g[a][a];}
struct Params {double nu,gd,supg,pspg;int bf;int formulation=0;};
static_assert(sizeof(Params)==40,"ElementParams ABI");
struct Quad {Basis b[12];V adv[12],strong[12];double N[4],w,nu,tm,tc;};
HD void rule_legacy(int k,double* N,double& w){const double x[3]={.11270166537925831148,.5,.88729833462074168852},v[3]={5./18,4./9,5./18};int i=k/9,j=k/3%3,l=k%3;double a=x[i],b=x[j],c=x[l];N[0]=(1-a)*(1-b)*(1-c);N[1]=a;N[2]=(1-a)*b;N[3]=(1-a)*(1-b)*c;w=6*v[i]*v[j]*v[l]*(1-a)*(1-a)*(1-b);}
// Normalized weights on affine tetrahedron. Four-point rule exact through degree 2.
HD void rule_light(int k,double* N,double& w){for(int j=0;j<4;j++)N[j]=.13819660112501051518;N[k]=.58541019662496845446;w=.25;}
// 4x3x3 Duffy rule exact for total polynomial degree <=4 (including Jacobian).
HD void rule_static_legacy(int k,double* N,double& w){const double x[4]={.0694318442029737124,.330009478207571868,.669990521792428132,.930568155797026288},v[4]={.173927422568726929,.326072577431273071,.326072577431273071,.173927422568726929};const double y[3]={.11270166537925831148,.5,.88729833462074168852},z[3]={5./18,4./9,5./18};int i=k/9,j=k/3%3,l=k%3;double a=x[i],b=y[j],c=y[l];N[0]=(1-a)*(1-b)*(1-c);N[1]=a;N[2]=(1-a)*b;N[3]=(1-a)*(1-b)*c;w=6*v[i]*z[j]*z[l]*(1-a)*(1-a)*(1-b);}
HD void rule(int k,double* N,double& w,int mode=0){
 if(mode&LEGACY_QUADRATURE){rule_legacy(k,N,w);return;}
 if(k<12){int group=k/4,special=k%4;const double a[3]={.3561913862225449,.877978124396166,.0329863295731731};const double b[3]={.2146028712591517,.0406739585346113,.3223378901422757};const double weights[3]={.0399227502581679,.0100772110553207,.0553571815436544};for(int j=0;j<4;j++)N[j]=j==special?a[group]:b[group];w=weights[group];}
 else if(k<24){int i=(k-12)/3,j=(k-12)%3;if(j>=i)++j;for(int l=0;l<4;l++)N[l]=l==i?.2696723314583159:(l==j?.6030056647916491:.0636610018750175);w=.0482142857142857;}
 else{for(int j=0;j<4;j++)N[j]=.25;w=0.;}
}
HD void rule_static_wall(int k,double* N,double& w,int mode=0){if(mode&LEGACY_QUADRATURE)rule_static_legacy(k,N,w);else rule(k,N,w,mode);}
// Preserve the validated quadratic rate summation, including operation order.
// Additive algebraic alternative uses the same directional metric and diffusion scale.
HD float tau_sqrt(float x){return sqrtf(x);}
HD double tau_sqrt(double x){return sqrt(x);}
template<class T,class Vec,class Geometry> HD T momentum_tau(Vec wind,const Geometry& g,T nu,int mode){
 if(mode&ALGEBRAIC_TAU){T adv=0;for(int a=0;a<3;a++)for(int b=0;b<3;b++)adv+=wind[a]*g.metric[a][b]*wind[b];return T(1)/(tau_sqrt(T(fmax(T(0),adv)))+T(6)*nu*tau_sqrt(g.m2));}
 T m=T(36)*nu*nu*g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)m+=wind[a]*g.metric[a][b]*wind[b];return T(1)/tau_sqrt(m);
}
HD double scalar_tau(V wind,const Geo& g,double D,double react,int mode){double adv=0;for(int a=0;a<3;a++)for(int b=0;b<3;b++)adv+=wind[a]*g.metric[a][b]*wind[b];if(mode&ALGEBRAIC_TAU)return 1/(sqrt(fmax(0.,adv))+6*D*sqrt(g.m2)+fabs(react));return 1/sqrt(36*D*D*g.m2+adv+react*react);}
HD bool prepare(const Geo& g,const Face* f,int nf,const double* u,const double* nut,Params p,int k,Quad& z,int light=0){z={};if(light)rule_light(k,z.N,z.w);else rule(k,z.N,z.w,p.formulation);z.w*=g.vol;basis(g,f,p.bf?nf:0,z.N,z.b);V wind{},gn{};z.nu=p.nu;for(int i=0;i<4;i++){z.nu+=nut[i]*z.N[i];for(int d=0;d<3;d++)gn[d]+=nut[i]*g.g[i][d];}for(int i=0;i<12;i++)for(int d=0;d<3;d++)wind[d]+=z.b[i].v[d]*u[i];z.tm=momentum_tau(wind,g,z.nu,p.formulation);z.tc=1/(z.tm*g.g2);if(!(z.nu>0)||!std::isfinite(z.tc)||!std::isfinite(z.tm))return false;for(int i=0;i<12;i++)for(int a=0;a<3;a++){auto& b=z.b[i];for(int d=0;d<3;d++){z.adv[i][a]+=b.g[a][d]*wind[d];z.strong[i][a]-=gn[d]*(b.g[a][d]+b.g[d][a]);}z.strong[i][a]+=z.adv[i][a]-z.nu*b.viscstrong[a]+2./3*gn[a]*b.div;}return true;}
// Entry ordering A(144), B(48), D(48), G(48), C(16); B,D are 4x12, G 12x4.
constexpr int entries=304;
HD double entry(const Geo& g,const Quad& q,Params p,int k,int split=0,int stab_only=0){double v=0;if(k<144){int i=k/12,j=k%12;auto a=q.b[i],b=q.b[j];double vm=-2./3*a.div*b.div;for(int d=0;d<3;d++)for(int e=0;e<3;e++)vm+=a.g[d][e]*(b.g[d][e]+b.g[e][d]);v=(stab_only?0.:((q.nu-(split?p.nu:0))*vm+dot(a.v,q.adv[j])))+p.gd*q.tc*a.div*b.div+p.supg*q.tm*dot(q.adv[i],q.strong[j]);}else if(k<192){int i=(k-144)/12,j=(k-144)%12;v=split?0.:-q.N[i]*q.b[j].div;}else if(k<240){int i=(k-192)/12,j=(k-192)%12;v=(split?0.:-q.N[i]*q.b[j].div)-p.pspg*q.tm*dot(g.g[i],q.strong[j]);}else if(k<288){int i=(k-240)/4,j=(k-240)%4;v=(split?0.:-q.N[j]*q.b[i].div)+p.supg*q.tm*dot(q.adv[i],g.g[j]);}else{int i=(k-288)/4,j=(k-288)%4;v=p.pspg*q.tm*dot(g.g[i],g.g[j]);}return q.w*v;}
struct WallState {V ut;double speed,fr,beta,yp,omega;};
HD WallState wallstate(const Geo& g,const Face* f,int nf,int idx,const double* u,const double* k,Params p){double N[4]={.25,.25,.25,.25};Basis b[12];basis(g,f,p.bf?nf:0,N,b);WallState w{};auto F=f[idx];double kc=0;for(int i=0;i<4;i++)kc+=k[i]/4;for(int i=0;i<12;i++)for(int d=0;d<3;d++)w.ut[d]+=b[i].v[d]*u[i];double un=dot(w.ut,F.n);for(int d=0;d<3;d++)w.ut[d]-=un*F.n[d];w.speed=sqrt(dot(w.ut,w.ut));double lo=0,hi=fmax(w.speed+sqrt(p.nu*w.speed/F.y),1e-9);for(int i=0;i<45;i++){double mid=(lo+hi)/2,up=w.speed/fmax(mid,1e-20),t=.4*up;double sp=up+exp(-2.2)*(exp(fmin(t,700.))-1-t-t*t/2-t*t*t/6);if(sp>F.y*mid/p.nu)lo=mid;else hi=mid;}w.fr=(lo+hi)/2;w.beta=w.speed>1e-10?w.fr*w.fr/w.speed:p.nu/F.y;w.yp=w.fr*F.y/p.nu;double lam=exp(-F.y*sqrt(fmax(kc,1e-12))/p.nu/10);w.omega=lam*6*p.nu/(.075*F.y*F.y)+(1-lam)*w.fr/(.3*.4*F.y);return w;}
HD double wall_matrix(Face f,WallState w,int i,int j){int a=i/3,b=j/3,r=i%3,s=j%3;return f.area*w.beta*(1+(r==s))/12*((a==b?1.:0.)-f.n[a]*f.n[b]);}
}
#undef HD
