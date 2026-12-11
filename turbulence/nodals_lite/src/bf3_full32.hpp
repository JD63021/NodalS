// FP32 dynamic wall volume operator; geometry construction, wall law, global CSR stay FP64.
namespace lr32 {
struct V { float x[3]; AD float& operator[](int i){return x[i];} AD float operator[](int i)const{return x[i];} };
AD float dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Geo {V g[4]; float metric[3][3], m2,g2,vol;};
struct Face {int local[3]; V n; float area,y;};
struct Params {float nu,gd,supg,pspg;int bf;int formulation;};
AD void rule(int k,float* N,float& w,int mode){if(!(mode&tet::LEGACY_QUADRATURE)){double dN[4],dw;tet::rule(k,dN,dw,mode);for(int i=0;i<4;i++)N[i]=float(dN[i]);w=float(dw);return;}const float x[3]={.11270166537925831148f,.5f,.88729833462074168852f},v[3]={5.f/18,4.f/9,5.f/18};int i=k/9,j=k/3%3,l=k%3;float a=x[i],b=x[j],c=x[l];N[0]=(1-a)*(1-b)*(1-c);N[1]=a;N[2]=(1-a)*b;N[3]=(1-a)*(1-b)*c;w=6*v[i]*v[j]*v[l]*(1-a)*(1-a)*(1-b);}
struct Work {Geo g; Face f[4]; int nf; float u[12],nut[4];};
struct Request {Params p;};
struct MomentData {V gn;float nu_int,tm_int,tc_int,adv_tm[4],conv[16],advadv[16],gg[16];};
AD float moment_viscstrong(const MomentData&m,V gj,int a,int b){return -(a==b?dot(m.gn,gj):0.f)-m.gn[b]*gj[a]+2.f/3*m.gn[a]*gj[b];}
AD float moment_entry(Request r,const Work&w,const MomentData&m,int k){
 if(k<144){int i=k/12,j=k%12,a=i/4,b=j/4,ii=i%4,jj=j%4,ij=4*ii+jj;auto gi=w.g.g[ii],gj=w.g.g[jj];
 float vm=(a==b?m.gg[ij]:0.f)+gi[b]*gj[a]-2.f/3*gi[a]*gj[b];
 return m.nu_int*vm+(a==b?m.conv[ij]+r.p.supg*m.advadv[ij]:0.f)+r.p.gd*m.tc_int*gi[a]*gj[b]+r.p.supg*m.adv_tm[ii]*moment_viscstrong(m,gj,a,b);}
 if(k<192)return 0.f;
 if(k<240){int i=(k-192)/12,j=(k-192)%12,b=j/4,jj=j%4;auto gi=w.g.g[i],gj=w.g.g[jj];float v=0.f;for(int a=0;a<3;a++)v+=gi[a]*moment_viscstrong(m,gj,a,b);return -r.p.pspg*(gi[b]*m.adv_tm[jj]+m.tm_int*v);}
 if(k<288){int i=(k-240)/4,j=(k-240)%4;return r.p.supg*m.adv_tm[i%4]*w.g.g[j][i/4];}
 return r.p.pspg*m.tm_int*m.gg[k-288];
}
struct LRBubble {float val; V grad,strong; float adv;};
struct LRQuad {float N[4],w,nu,tm,tc,adv[4]; LRBubble b[4];};
struct LRData {LRQuad q[27];MomentData m;float coeff[4][12];float A[16][16],D[4][16],G[16][4];};
AD void lr_coeff(const Work&w,LRData&d,int f){for(int i=0;i<12;i++){bool on=false;for(int j=0;j<3;j++)on=on||i%4==w.f[f].local[j];d.coeff[f][i]=on?(-20.f/27*w.f[f].n[i/4]):0.f;}}
AD bool lr_quad(Request r,const Work&w,const LRData&d,int q,LRQuad&z){
 rule(q,z.N,z.w,r.p.formulation);z.w*=w.g.vol;z.nu=r.p.nu;V wind{},gn{};
 for(int i=0;i<4;i++){z.nu+=w.nut[i]*z.N[i];for(int a=0;a<3;a++){wind[a]+=z.N[i]*w.u[4*a+i];gn[a]+=w.nut[i]*w.g.g[i][a];}}
 // Each scalar bubble and gradient computed exactly once, not once per corrected basis.
 for(int f=0;f<w.nf;f++){
  auto F=w.f[f];auto &b=z.b[f];int i=F.local[0],j=F.local[1],k=F.local[2];b.val=27*z.N[i]*z.N[j]*z.N[k];b.grad={};V hn{};float lap=0.f;
  for(int a=0;a<3;a++){int p=F.local[a],s=F.local[(a+1)%3],t=F.local[(a+2)%3];auto gs=w.g.g[s],gt=w.g.g[t];float h=27*z.N[p];lap+=2*h*dot(gs,gt);float ds=dot(gs,F.n),dt=dot(gt,F.n);
   for(int l=0;l<3;l++){b.grad[l]+=27*z.N[s]*z.N[t]*w.g.g[p][l];hn[l]+=h*(gs[l]*dt+gt[l]*ds);}}
  float alpha=0.f;for(int l=0;l<12;l++)alpha+=d.coeff[f][l]*w.u[l];for(int a=0;a<3;a++){wind[a]+=alpha*b.val*F.n[a];b.strong[a]=F.n[a]*lap+hn[a]/3;}
 }
 float tm=tet::momentum_tau(wind,w.g,z.nu,r.p.formulation),tc=1/(tm*w.g.g2);if(!(z.nu>0)||!std::isfinite(tm)||!std::isfinite(tc))return false;z.tm=z.w*tm;z.tc=z.w*tc;
 for(int i=0;i<4;i++)z.adv[i]=dot(wind,w.g.g[i]);
 for(int f=0;f<w.nf;f++){auto &b=z.b[f];V n=w.f[f].n;float gn_g=dot(gn,b.grad),gn_n=dot(gn,n),div=dot(n,b.grad);b.adv=dot(wind,b.grad);for(int a=0;a<3;a++)b.strong[a]=n[a]*(b.adv-gn_g)-gn_n*b.grad[a]-z.nu*b.strong[a]+2.f/3*gn[a]*div;}
 return true;
}
AD void lr_moment(Request r,const Work&w,LRData&d,int k){auto &m=d.m;int i=k/4,j=k%4;float conv=0.f,advadv=0.f;for(int q=0;q<27;q++){const auto&z=d.q[q];conv+=z.w*z.N[i]*z.adv[j];advadv+=z.tm*z.adv[i]*z.adv[j];}m.conv[k]=conv;m.advadv[k]=advadv;m.gg[k]=dot(w.g.g[i],w.g.g[j]);
 if(k<4){float a=0.f;for(int q=0;q<27;q++)a+=d.q[q].tm*d.q[q].adv[k];m.adv_tm[k]=a;}
 if(k==0){m.gn={};m.nu_int=m.tm_int=m.tc_int=0.f;for(int l=0;l<4;l++)for(int a=0;a<3;a++)m.gn[a]+=w.nut[l]*w.g.g[l][a];for(int q=0;q<27;q++){const auto&z=d.q[q];m.nu_int+=z.w*(z.nu-r.p.nu);m.tm_int+=z.tm;m.tc_int+=z.tc;}}
}
struct LRPrimitive {V dir,grad,strong;float val,adv,div;};
AD LRPrimitive lr_primitive(const Work&w,const LRQuad&z,V gn,int i){LRPrimitive b{};if(i<12){int a=i/4,j=i%4;b.dir[a]=1.f;b.grad=w.g.g[j];b.val=z.N[j];b.adv=z.adv[j];for(int l=0;l<3;l++)b.strong[l]=(l==a?b.adv-dot(gn,b.grad):0.f)-gn[a]*b.grad[l]+2.f/3*gn[l]*b.grad[a];}else{auto &q=z.b[i-12];b.dir=w.f[i-12].n;b.grad=q.grad;b.val=q.val;b.adv=q.adv;b.strong=q.strong;}b.div=dot(b.dir,b.grad);return b;}
// Same 27-point stabilization quadrature, shared weighted bubble moments.
struct LRStabData {float advb[4][4],divb[4],badv[4];V advstrong[4][4],strong[4];};
AD void lr_stab_moment(const Work&w,const LRData&d,LRStabData&s,int k){int f=k/4,i=k%4;float ab=0.f,db=0.f,ba=0.f;V as{},bs{};V n=w.f[f].n;
 for(int q=0;q<27;q++){const auto&z=d.q[q];const auto&b=z.b[f];ab+=z.tm*z.adv[i]*b.adv;for(int a=0;a<3;a++)as[a]+=z.tm*z.adv[i]*b.strong[a];if(i==0){db+=z.tc*dot(n,b.grad);ba+=z.tm*b.adv;for(int a=0;a<3;a++)bs[a]+=z.tm*b.strong[a];}}
 s.advb[f][i]=ab;s.advstrong[f][i]=as;if(i==0){s.divb[f]=db;s.badv[f]=ba;s.strong[f]=bs;}
}
AD float lr_stab_cross(Request r,const Work&w,const LRData&d,const LRStabData&s,int i,int j){
 if(i<12){int a=i/4,k=i%4,f=j-12;return r.p.gd*w.g.g[k][a]*s.divb[f]+r.p.supg*s.advstrong[f][k][a];}
 int f=i-12,b=j/4,k=j%4;V n=w.f[f].n;float strong=0.f;for(int a=0;a<3;a++)strong+=n[a]*moment_viscstrong(d.m,w.g.g[k],a,b);return r.p.gd*s.divb[f]*w.g.g[k][b]+r.p.supg*(n[b]*s.advb[f][k]+strong*s.badv[f]);
}
AD void lr_aug(Request r,const Work&w,LRData&d,int k
,const LRStabData& stab
){int n=12+w.nf;V gn=d.m.gn;
 if(k<n*n){int i=k/n,j=k%n;float v=0.f;
  if(i<12&&j<12){
   v=moment_entry(r,w,d.m,12*i+j);
  }else{
   if(i<12||j<12)v+=lr_stab_cross(r,w,d,stab,i,j);
   for(int q=0;q<27;q++){const auto&z=d.q[q];auto a=lr_primitive(w,z,gn,i),b=lr_primitive(w,z,gn,j);
    float dd=dot(a.dir,b.dir);float vm=dd*dot(a.grad,b.grad)+dot(a.dir,b.grad)*dot(b.dir,a.grad)-2.f/3*a.div*b.div;v+=z.w*((z.nu-r.p.nu)*vm+dd*a.val*b.adv);
    if(i>=12&&j>=12)
    v+=r.p.gd*z.tc*a.div*b.div+r.p.supg*z.tm*a.adv*dot(a.dir,b.strong);
   }
  }d.A[i][j]=v;return;}
 k-=n*n;if(k<4*n){int i=k/n,j=k%n;float v=0.f;if(j<12)v=moment_entry(r,w,d.m,192+12*i+j);else {
 v=-r.p.pspg*dot(w.g.g[i],stab.strong[j-12]);
 }d.D[i][j]=v;return;}
 k-=4*n;int i=k/4,j=k%4;float v=0.f;if(i<12)v=moment_entry(r,w,d.m,240+4*i+j);else {
 v=r.p.supg*stab.badv[i-12]*dot(w.f[i-12].n,w.g.g[j]);
 }d.G[i][j]=v;
}
AD float lr_final(Request r,const Work&w,const LRData&d,int k){if(k<144){int i=k/12,j=k%12;float v=d.A[i][j];for(int f=0;f<w.nf;f++){float ci=d.coeff[f][i],cj=d.coeff[f][j];v+=ci*d.A[12+f][j]+cj*d.A[i][12+f];for(int g=0;g<w.nf;g++)v+=ci*d.A[12+f][12+g]*d.coeff[g][j];}return v;}if(k<192)return 0.f;if(k<240){int i=(k-192)/12,j=(k-192)%12;float v=d.D[i][j];for(int f=0;f<w.nf;f++)v+=d.D[i][12+f]*d.coeff[f][j];return v;}if(k<288){int i=(k-240)/4,j=(k-240)%4;float v=d.G[i][j];for(int f=0;f<w.nf;f++)v+=d.coeff[f][i]*d.G[12+f][j];return v;}return moment_entry(r,w,d.m,k);}

AD void convert(const tet::Work&w,Work&f){f.nf=w.nf;f.g.vol=float(w.g.vol);f.g.m2=float(w.g.m2);f.g.g2=float(w.g.g2);for(int i=0;i<4;i++){f.nut[i]=float(w.nut[i]);for(int a=0;a<3;a++)f.g.g[i][a]=float(w.g.g[i][a]);}for(int a=0;a<3;a++)for(int b=0;b<3;b++)f.g.metric[a][b]=float(w.g.metric[a][b]);for(int j=0;j<12;j++)f.u[j]=float(w.u[j]);for(int j=0;j<w.nf;j++){for(int a=0;a<3;a++){f.f[j].local[a]=w.f[j].local[a];f.f[j].n[a]=float(w.f[j].n[a]);}f.f[j].area=float(w.f[j].area);f.f[j].y=float(w.f[j].y);}}
AD Request params(tet::Request r){return {{float(r.p.nu),float(r.p.gd),float(r.p.supg),float(r.p.pspg),r.p.bf,r.p.formulation}};}
} // namespace lr32
inline bool lr_cpu(Request r,const Work&w,double*sum){lr32::Work f;lr32::convert(w,f);auto p=lr32::params(r);lr32::LRData d;lr32::LRStabData s;for(int j=0;j<f.nf;j++)lr32::lr_coeff(f,d,j);for(int q=0;q<27;q++)if(!lr32::lr_quad(p,f,d,q,d.q[q]))return false;for(int i=0;i<16;i++)lr32::lr_moment(p,f,d,i);for(int i=0;i<4*f.nf;i++)lr32::lr_stab_moment(f,d,s,i);int n=12+f.nf;for(int k=0;k<n*n+8*n;k++)lr32::lr_aug(p,f,d,k,s);for(int k=0;k<entries;k++){sum[k]=double(lr32::lr_final(p,f,d,k));if(!std::isfinite(sum[k]))return false;}return true;}
#ifdef __CUDACC__
__global__ void lr_wall_kernel(Request r,const int*ids){int e=ids[blockIdx.x],t=threadIdx.x;__shared__ Work w;__shared__ lr32::Work f;__shared__ lr32::LRData d;__shared__ lr32::LRStabData s;__shared__ int bad;
 if(!t){bad=!load(r,e,w);if(!bad)lr32::convert(w,f);}__syncthreads();if(bad){if(!t)fail(r.err);return;}auto p=lr32::params(r);
 if(t<16)make_slot(r,w,t);if(t<f.nf)lr32::lr_coeff(f,d,t);__syncthreads();
 if(t<27&&!lr32::lr_quad(p,f,d,t,d.q[t]))atomicExch(&bad,1);__syncthreads();if(bad){if(!t)fail(r.err);return;}
 if(t<16)lr32::lr_moment(p,f,d,t);if(t<4*f.nf)lr32::lr_stab_moment(f,d,s,t);__syncthreads();int n=12+f.nf;
 for(int k=t;k<n*n+8*n;k+=128)lr32::lr_aug(p,f,d,k,s);__syncthreads();
 for(int k=t;k<entries;k+=128){double v=double(lr32::lr_final(p,f,d,k));if(v!=0.)store(r,w,k,v);}
#ifdef NODALS_WALL_SPLIT
 if(!wall_split_active(r)&&t<w.nf)wall(r,w,e,t);
#else
 if(t<w.nf)wall(r,w,e,t);
#endif

}
#endif
