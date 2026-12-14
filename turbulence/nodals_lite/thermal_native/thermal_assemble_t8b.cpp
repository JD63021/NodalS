// Native dimensional P1 thermal assembly. Reuse the small T8 CPU/CUDA runtime.
#include "thermal_bic.cpp"
#ifdef __CUDACC__
#define ATADD(p,v) atomicAdd(p,v)
#else
#define ATADD(p,v) (*(p)+=(v))
#endif
K void fluid_elements(int ne,const int*E,const double*g,const double*V,const double*u,const double*a,const double*coeff,const double*N4,const double*N24,const double*w24,const int*slots,double*val,double*divint,double rhocp,double supg){LOOP(ne){
 const int*e=E+4*i;const double*G=g+12*i;const double*cf=coeff+12*i;double ga[3]={},metric[9]={},d0=0.,gg=0.,B[16]={},div2=0.;bool wall=false;
 for(int j=0;j<4;j++)for(int k=0;k<3;k++){ga[k]+=a[e[j]]*G[3*j+k];d0+=u[3*e[j]+k]*G[3*j+k];wall|=(cf[3*j+k]!=0.);for(int l=0;l<3;l++)metric[3*k+l]+=0.7937005259840997374*G[3*j+k]*G[3*j+l];}
 for(int k=0;k<9;k++)gg+=metric[k]*metric[k];
 int nq=wall?24:4;
 for(int q=0;q<nq;q++){
  const double*N=(wall?N24:N4)+4*q;double wt=wall?w24[q]:.25;double wind[3]={},alpha=0.,div=d0;
  for(int j=0;j<4;j++){alpha+=N[j]*a[e[j]];for(int k=0;k<3;k++)wind[k]+=N[j]*u[3*e[j]+k];}
  if(wall)for(int f=0;f<4;f++){double bubble=27.;for(int j=0;j<4;j++)if(j!=f)bubble*=N[j];for(int k=0;k<3;k++)wind[k]+=bubble*cf[3*f+k];for(int j=0;j<4;j++)if(j!=f){double db=27.;for(int l=0;l<4;l++)if(l!=f&&l!=j)db*=N[l];for(int k=0;k<3;k++)div+=db*cf[3*f+k]*G[3*j+k];}}
  double wg=0.,adv[4]={},strong[4]={};for(int k=0;k<3;k++)for(int l=0;l<3;l++)wg+=wind[k]*metric[3*k+l]*wind[l];double tau=1./sqrt(wg+36.*alpha*alpha*gg);
  for(int j=0;j<4;j++){double ag=0.;for(int k=0;k<3;k++){adv[j]+=wind[k]*G[3*j+k];ag+=ga[k]*G[3*j+k];}strong[j]=adv[j]+div*N[j]-ag;}
  for(int j=0;j<4;j++)for(int l=0;l<4;l++){double grad=0.;for(int k=0;k<3;k++)grad+=G[3*j+k]*G[3*l+k];B[4*j+l]+=wt*(alpha*grad-adv[j]*N[l]+supg*tau*adv[j]*strong[l]);}div2+=wt*div*div;
 }
 for(int j=0;j<16;j++)ATADD(val+slots[16*i+j],rhocp*V[i]*B[j]);divint[i]=V[i]*div2;
}}
K void wall_coeff(int nw,const int*W,const int*owner,const int*opp,const double*normal,const double*u,int bf,double*coef,double*defect){LOOP(nw){double vn=0.;for(int j=0;j<3;j++)for(int k=0;k<3;k++)vn+=u[3*W[3*i+j]+k]*normal[3*i+k];double amp=bf?-20./27.*vn:0.;for(int k=0;k<3;k++)coef[12*owner[i]+3*opp[i]+k]=amp*normal[3*i+k];defect[i]=vn/3.+.45*amp;}}
K void outlet(int no,const int*O,const double*area,const double*axis,const double*u,const int*slots,double*val,double rhocp){LOOP(no){double B[9]={};for(int q=0;q<4;q++){double N[3]={1./3,1./3,1./3};double w=-27./48;if(q){N[0]=N[1]=N[2]=.2;N[q-1]=.6;w=25./48;}double un=0.;for(int j=0;j<3;j++)for(int k=0;k<3;k++)un+=N[j]*u[3*O[3*i+j]+k]*axis[k];for(int j=0;j<3;j++)for(int l=0;l<3;l++)B[3*j+l]+=w*un*N[j]*N[l];}for(int j=0;j<9;j++)ATADD(val+slots[9*i+j],rhocp*area[i]*B[j]);}}
K void solid_elements(int ne,const int*E,const double*g,const double*V,const int*slots,double*val,double*b,double ks,double qv){LOOP(ne){for(int j=0;j<4;j++){ATADD(b+E[4*i+j],qv*V[i]/4.);for(int l=0;l<4;l++){double dot=0.;for(int k=0;k<3;k++)dot+=g[12*i+3*j+k]*g[12*i+3*l+k];ATADD(val+slots[16*i+4*j+l],ks*V[i]*dot);}}}}
K void interface_faces(int nw,const double*ha,const int*slots,double*val){LOOP(nw){for(int j=0;j<6;j++)for(int l=0;l<7;l++){double test=j<3?-1./3:1./3;double trial=l<4?-1./4:1./3;ATADD(val+slots[42*i+7*j+l],ha[i]*test*trial);}}}
extern "C" int thermal_assemble(int mode,int nnz,int n,int nf,int ne,int no,int nw,const int*E,const double*g,const double*V,const double*u,const double*a,const int*O,const double*oa,const double*axis,const int*W,const int*owner,const int*opp,const double*normal,const double*N4,const double*N24,const double*w24,const int*eslot,const int*oslot,const int*wslot,const double*ha,double rhocp,double supg,int bf,double ks,double qv,double*out,double*b,double*stats,char*msg,int mlen){try{
 auto t=Clock::now();Buf<double> values(nnz),rhs(mode==1?n:0);stats[0]=0.;stats[1]=0.;stats[2]=0.;
 if(mode==0){Buf<int> e(4*ne,E),o(3*no,O),w(3*nw,W),ow(nw,owner),op(nw,opp),sl(16*ne,eslot),osl(9*no,oslot);Buf<double> gg(12*ne,g),vv(ne,V),uu(3*nf,u),aa(nf,a),area(no,oa),ax(3,axis),normals(3*nw,normal),q4(16,N4),q24(96,N24),wt(24,w24),coef(12*ne),def(nw),div(ne);stats[0]=secs(t);t=Clock::now();RUN(wall_coeff,nw,w.p,ow.p,op.p,normals.p,uu.p,bf,coef.p,def.p);RUN(fluid_elements,ne,e.p,gg.p,vv.p,uu.p,aa.p,coef.p,q4.p,q24.p,wt.p,sl.p,values.p,div.p,rhocp,supg);RUN(outlet,no,o.p,area.p,ax.p,uu.p,osl.p,values.p,rhocp);values.get(out);std::vector<double> dd(ne),df(nw);div.get(dd.data());def.get(df.data());for(double x:dd)stats[2]+=x;for(double x:df)stats[3]=std::max(stats[3],std::abs(x));stats[1]=secs(t);}
 else if(mode==1){Buf<int> e(4*ne,E),sl(16*ne,eslot);Buf<double>gg(12*ne,g),vv(ne,V);stats[0]=secs(t);t=Clock::now();RUN(solid_elements,ne,e.p,gg.p,vv.p,sl.p,values.p,rhs.p,ks,qv);values.get(out);rhs.get(b);stats[1]=secs(t);}
 else if(mode==2){Buf<int> sl(42*nw,wslot);Buf<double> h(nw,ha);stats[0]=secs(t);t=Clock::now();RUN(interface_faces,nw,h.p,sl.p,values.p);values.get(out);stats[1]=secs(t);}else throw std::runtime_error("invalid assembly mode");return 0;
 }catch(const std::exception&e){std::snprintf(msg,mlen,"%s",e.what());return 1;}}
