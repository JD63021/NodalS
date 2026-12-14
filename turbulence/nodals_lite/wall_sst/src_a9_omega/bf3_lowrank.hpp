// Included inside namespace tet after moment_entry. Dynamic variant 1 only.
// A corrected velocity basis is P1 + sum_f c_fi b_f n_f.
// Integrate in augmented P1/bubble space, then transform once per cell.
struct LRBubble {double val; V grad,strong; double adv;};
struct LRQuad {double N[4],w,nu,tm,tc,adv[4]; LRBubble b[4];};
struct LRData {LRQuad q[27];MomentData m;double coeff[4][12];double A[16][16],D[4][16],G[16][4];};
AD bool lr_active(Request r,const Work&w){return r.variant==1&&r.fast_interior>=2&&r.p.bf&&w.nf&&r.cross_mode==0;}
AD void lr_coeff(const Work&w,LRData&d,int f){for(int i=0;i<12;i++){bool on=false;for(int j=0;j<3;j++)on=on||i%4==w.f[f].local[j];d.coeff[f][i]=on?(-20./27*w.f[f].n[i/4]):0.;}}
AD bool lr_quad(Request r,const Work&w,const LRData&d,int q,LRQuad&z){
 rule(q,z.N,z.w);z.w*=w.g.vol;z.nu=r.p.nu;V wind{},gn{};
 for(int i=0;i<4;i++){z.nu+=w.nut[i]*z.N[i];for(int a=0;a<3;a++){wind[a]+=z.N[i]*w.u[4*a+i];gn[a]+=w.nut[i]*w.g.g[i][a];}}
 // Each scalar bubble and gradient computed exactly once, not once per corrected basis.
 for(int f=0;f<w.nf;f++){
  auto F=w.f[f];auto &b=z.b[f];int i=F.local[0],j=F.local[1],k=F.local[2];b.val=27*z.N[i]*z.N[j]*z.N[k];b.grad={};V hn{};double lap=0.;
  for(int a=0;a<3;a++){int p=F.local[a],s=F.local[(a+1)%3],t=F.local[(a+2)%3];auto gs=w.g.g[s],gt=w.g.g[t];double h=27*z.N[p];lap+=2*h*dot(gs,gt);double ds=dot(gs,F.n),dt=dot(gt,F.n);
   for(int l=0;l<3;l++){b.grad[l]+=27*z.N[s]*z.N[t]*w.g.g[p][l];hn[l]+=h*(gs[l]*dt+gt[l]*ds);}}
  double alpha=0.;for(int l=0;l<12;l++)alpha+=d.coeff[f][l]*w.u[l];for(int a=0;a<3;a++){wind[a]+=alpha*b.val*F.n[a];b.strong[a]=F.n[a]*lap+hn[a]/3;}
 }
 double metric=36*z.nu*z.nu*w.g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)metric+=wind[a]*w.g.metric[a][b]*wind[b];double tm=1/sqrt(metric),tc=1/(tm*w.g.g2);if(!(z.nu>0)||!std::isfinite(tm)||!std::isfinite(tc))return false;z.tm=z.w*tm;z.tc=z.w*tc;
 for(int i=0;i<4;i++)z.adv[i]=dot(wind,w.g.g[i]);
 for(int f=0;f<w.nf;f++){auto &b=z.b[f];V n=w.f[f].n;double gn_g=dot(gn,b.grad),gn_n=dot(gn,n),div=dot(n,b.grad);b.adv=dot(wind,b.grad);for(int a=0;a<3;a++)b.strong[a]=n[a]*(b.adv-gn_g)-gn_n*b.grad[a]-z.nu*b.strong[a]+2./3*gn[a]*div;}
 return true;
}
AD void lr_moment(Request r,const Work&w,LRData&d,int k){auto &m=d.m;int i=k/4,j=k%4;double conv=0.,advadv=0.;for(int q=0;q<27;q++){const auto&z=d.q[q];conv+=z.w*z.N[i]*z.adv[j];advadv+=z.tm*z.adv[i]*z.adv[j];}m.conv[k]=conv;m.advadv[k]=advadv;m.gg[k]=dot(w.g.g[i],w.g.g[j]);
 if(k<4){double a=0.;for(int q=0;q<27;q++)a+=d.q[q].tm*d.q[q].adv[k];m.adv_tm[k]=a;}
 if(k==0){m.gn={};m.nu_int=m.tm_int=m.tc_int=0.;for(int l=0;l<4;l++)for(int a=0;a<3;a++)m.gn[a]+=w.nut[l]*w.g.g[l][a];for(int q=0;q<27;q++){const auto&z=d.q[q];m.nu_int+=z.w*(z.nu-r.p.nu);m.tm_int+=z.tm;m.tc_int+=z.tc;}}
}
struct LRPrimitive {V dir,grad,strong;double val,adv,div;};
AD LRPrimitive lr_primitive(const Work&w,const LRQuad&z,V gn,int i){LRPrimitive b{};if(i<12){int a=i/4,j=i%4;b.dir[a]=1.;b.grad=w.g.g[j];b.val=z.N[j];b.adv=z.adv[j];for(int l=0;l<3;l++)b.strong[l]=(l==a?b.adv-dot(gn,b.grad):0.)-gn[a]*b.grad[l]+2./3*gn[l]*b.grad[a];}else{auto &q=z.b[i-12];b.dir=w.f[i-12].n;b.grad=q.grad;b.val=q.val;b.adv=q.adv;b.strong=q.strong;}b.div=dot(b.dir,b.grad);return b;}
#ifdef NODALS_BF3_ANALYTIC
#include "bf3_poly.hpp"
#endif
#ifdef NODALS_BF3_STAB
#include "bf3_stab_moments.hpp"
#ifdef NODALS_BF3_FP32
#include "bf3_fp32.hpp"
#endif
#endif
AD void lr_aug(Request r,const Work&w,LRData&d,int k
#ifdef NODALS_BF3_ANALYTIC
,const LRPolyData& poly
#endif
#ifdef NODALS_BF3_STAB
,const LRStabData& stab
#endif
){int n=12+w.nf;V gn=d.m.gn;
#ifdef NODALS_BF3_FP32
 if(lr_fp_aug(r,w,d,k,stab))return;
#endif
#if !defined(NODALS_BF3_ANALYTIC) && !defined(NODALS_BF3_STAB)
 if(k<n*n){int i=k/n,j=k%n;double v=0.;if(i<12&&j<12)v=moment_entry(r,w,d.m,12*i+j);else for(int q=0;q<27;q++){const auto&z=d.q[q];auto a=lr_primitive(w,z,gn,i),b=lr_primitive(w,z,gn,j);double dd=dot(a.dir,b.dir);double vm=dd*dot(a.grad,b.grad)+dot(a.dir,b.grad)*dot(b.dir,a.grad)-2./3*a.div*b.div;v+=z.w*((z.nu-r.p.nu)*vm+dd*a.val*b.adv)+r.p.gd*z.tc*a.div*b.div+r.p.supg*z.tm*a.adv*dot(a.dir,b.strong);}d.A[i][j]=v;return;}
#else
 if(k<n*n){int i=k/n,j=k%n;double v=0.;
  if(i<12&&j<12){
#ifdef NODALS_BF3_ANALYTIC
   int a=i/4,b=j/4,ii=i%4,jj=j%4;const auto&m=d.m;
   v=lr_poly_entry(w,poly,i,j)+r.p.gd*m.tc_int*w.g.g[ii][a]*w.g.g[jj][b]+r.p.supg*((a==b?m.advadv[4*ii+jj]:0.)+m.adv_tm[ii]*moment_viscstrong(m,w.g.g[jj],a,b));
#else
   v=moment_entry(r,w,d.m,12*i+j);
#endif
  }else{
#ifdef NODALS_BF3_ANALYTIC
   v=lr_poly_entry(w,poly,i,j);
#endif
#ifdef NODALS_BF3_STAB
   if(i<12||j<12)v+=lr_stab_cross(r,w,d,stab,i,j);
#endif
   for(int q=0;q<27;q++){const auto&z=d.q[q];auto a=lr_primitive(w,z,gn,i),b=lr_primitive(w,z,gn,j);
#ifndef NODALS_BF3_ANALYTIC
    double dd=dot(a.dir,b.dir);double vm=dd*dot(a.grad,b.grad)+dot(a.dir,b.grad)*dot(b.dir,a.grad)-2./3*a.div*b.div;v+=z.w*((z.nu-r.p.nu)*vm+dd*a.val*b.adv);
#endif
#ifdef NODALS_BF3_STAB
    if(i>=12&&j>=12)
#endif
    v+=r.p.gd*z.tc*a.div*b.div+r.p.supg*z.tm*a.adv*dot(a.dir,b.strong);
   }
  }d.A[i][j]=v;return;}

#endif
 k-=n*n;if(k<4*n){int i=k/n,j=k%n;double v=0.;if(j<12)v=moment_entry(r,w,d.m,192+12*i+j);else {
#ifdef NODALS_BF3_STAB
 v=-r.p.pspg*dot(w.g.g[i],stab.strong[j-12]);
#else
 for(int q=0;q<27;q++){const auto&z=d.q[q];v-=r.p.pspg*z.tm*dot(w.g.g[i],z.b[j-12].strong);}
#endif
 }d.D[i][j]=v;return;}
 k-=4*n;int i=k/4,j=k%4;double v=0.;if(i<12)v=moment_entry(r,w,d.m,240+4*i+j);else {
#ifdef NODALS_BF3_STAB
 v=r.p.supg*stab.badv[i-12]*dot(w.f[i-12].n,w.g.g[j]);
#else
 for(int q=0;q<27;q++){const auto&z=d.q[q];v+=r.p.supg*z.tm*z.b[i-12].adv*dot(w.f[i-12].n,w.g.g[j]);}
#endif
 }d.G[i][j]=v;
}
AD double lr_final(Request r,const Work&w,const LRData&d,int k){if(k<144){int i=k/12,j=k%12;double v=d.A[i][j];for(int f=0;f<w.nf;f++){double ci=d.coeff[f][i],cj=d.coeff[f][j];v+=ci*d.A[12+f][j]+cj*d.A[i][12+f];for(int g=0;g<w.nf;g++)v+=ci*d.A[12+f][12+g]*d.coeff[g][j];}return v;}if(k<192)return 0.;if(k<240){int i=(k-192)/12,j=(k-192)%12;double v=d.D[i][j];for(int f=0;f<w.nf;f++)v+=d.D[i][12+f]*d.coeff[f][j];return v;}if(k<288){int i=(k-240)/4,j=(k-240)%4;double v=d.G[i][j];for(int f=0;f<w.nf;f++)v+=d.coeff[f][i]*d.G[12+f][j];return v;}return moment_entry(r,w,d.m,k);}
#ifdef NODALS_BF3_FULL32
#include "bf3_full32.hpp"
#else
inline bool lr_cpu(Request r,const Work&w,double*sum){LRData d;for(int f=0;f<w.nf;f++)lr_coeff(w,d,f);for(int q=0;q<27;q++)if(!lr_quad(r,w,d,q,d.q[q]))return false;for(int i=0;i<16;i++)lr_moment(r,w,d,i);int n=12+w.nf;
#ifdef NODALS_BF3_ANALYTIC
 LRPolyData poly;for(int i=0;i<4+w.nf;i++)lr_wind(w,d,i,poly.wind[i]);for(int i=0;i<(4+w.nf)*(4+w.nf);i++)lr_poly_pair(w,poly,i);
#endif
#ifdef NODALS_BF3_STAB
 LRStabData stab;for(int i=0;i<4*w.nf;i++)
#ifdef NODALS_BF3_FP32
 lr_fp_stab_moment(w,d,stab,i);
#else
 lr_stab_moment(w,d,stab,i);
#endif
#endif
 for(int i=0;i<n*n+8*n;i++)lr_aug(r,w,d,i
#ifdef NODALS_BF3_ANALYTIC
 ,poly
#endif
#ifdef NODALS_BF3_STAB
 ,stab
#endif
 );for(int k=0;k<entries;k++)sum[k]=lr_final(r,w,d,k);return true;}
#ifdef __CUDACC__
__global__ void lr_wall_kernel(Request r,const int* ids){int e=ids[blockIdx.x],t=threadIdx.x;__shared__ Work w;__shared__ LRData d;__shared__ int bad;
 if(!t)bad=!load(r,e,w);__syncthreads();if(bad){if(!t)fail(r.err);return;}
 if(t<16)make_slot(r,w,t);if(t<w.nf)lr_coeff(w,d,t);__syncthreads();
 #ifdef NODALS_BF3_ANALYTIC
 __shared__ LRPolyData poly;if(t<4+w.nf)lr_wind(w,d,t,poly.wind[t]);
#endif
 if(t<27&&!lr_quad(r,w,d,t,d.q[t]))atomicExch(&bad,1);__syncthreads();if(bad){if(!t)fail(r.err);return;}
 if(t<16)lr_moment(r,w,d,t);
#ifdef NODALS_BF3_ANALYTIC
 if(t<(4+w.nf)*(4+w.nf))lr_poly_pair(w,poly,t);
#endif
#ifdef NODALS_BF3_STAB
 __shared__ LRStabData stab;if(t<4*w.nf)
#ifdef NODALS_BF3_FP32
 lr_fp_stab_moment(w,d,stab,t);
#else
 lr_stab_moment(w,d,stab,t);
#endif
#endif
 __syncthreads();int n=12+w.nf;
 for(int k=t;k<n*n+8*n;k+=128)lr_aug(r,w,d,k
#ifdef NODALS_BF3_ANALYTIC
 ,poly
#endif
#ifdef NODALS_BF3_STAB
 ,stab
#endif
 );__syncthreads();
 for(int k=t;k<entries;k+=128){double v=lr_final(r,w,d,k);if(v!=0.)store(r,w,k,v);}if(t<w.nf)wall(r,w,e,t);
}
#endif

#endif // NODALS_BF3_FULL32
