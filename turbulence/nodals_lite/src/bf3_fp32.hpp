// FP32 bubble-dependent quadrature contractions, FP64 geometry, prepared
// quadrature state, P1 block, basis transform and sparse accumulation.
struct LRFloatV {float x[3]; AD float& operator[](int i){return x[i];} AD float operator[](int i)const{return x[i];}};
AD LRFloatV lr_fv(V a){return {{float(a[0]),float(a[1]),float(a[2])}};}
AD float lr_fdot(LRFloatV a,LRFloatV b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct LRFloatPrimitive {LRFloatV dir,grad,strong;float val,adv,div;};
AD LRFloatPrimitive lr_fp_primitive(const Work&w,const LRQuad&z,LRFloatV gn,int i){
 LRFloatPrimitive b{};
 if(i<12){int a=i/4,j=i%4;b.dir[a]=1.f;b.grad=lr_fv(w.g.g[j]);b.val=float(z.N[j]);b.adv=float(z.adv[j]);float v=b.adv-lr_fdot(gn,b.grad);for(int l=0;l<3;l++)b.strong[l]=(l==a?v:0.f)-gn[a]*b.grad[l]+(2.f/3.f)*gn[l]*b.grad[a];}
 else {auto &q=z.b[i-12];b.dir=lr_fv(w.f[i-12].n);b.grad=lr_fv(q.grad);b.val=float(q.val);b.adv=float(q.adv);b.strong=lr_fv(q.strong);}
 b.div=lr_fdot(b.dir,b.grad);return b;
}
AD void lr_fp_stab_moment(const Work&w,const LRData&d,LRStabData&s,int k){
 int f=k/4,i=k%4;float ab=0.f,db=0.f,ba=0.f;LRFloatV as{},bs{},n=lr_fv(w.f[f].n);
 for(int q=0;q<27;q++){const auto&z=d.q[q];const auto&b=z.b[f];float tm=float(z.tm),adv=float(z.adv[i]),badv=float(b.adv);auto strong=lr_fv(b.strong);ab+=tm*adv*badv;for(int a=0;a<3;a++)as[a]+=tm*adv*strong[a];if(i==0){db+=float(z.tc)*lr_fdot(n,lr_fv(b.grad));ba+=tm*badv;for(int a=0;a<3;a++)bs[a]+=tm*strong[a];}}
 s.advb[f][i]=double(ab);for(int a=0;a<3;a++)s.advstrong[f][i][a]=double(as[a]);if(i==0){s.divb[f]=double(db);s.badv[f]=double(ba);for(int a=0;a<3;a++)s.strong[f][a]=double(bs[a]);}
}
AD bool lr_fp_aug(Request r,const Work&w,LRData&d,int k,const LRStabData&stab){
 int n=12+w.nf;
 if(k>=n*n)return false;
 int i=k/n,j=k%n;if(i<12&&j<12)return false;
 float sum=0.f;auto gn=lr_fv(d.m.gn);float gd=float(r.p.gd),supg=float(r.p.supg);
 for(int q=0;q<27;q++){
  const auto&z=d.q[q];auto a=lr_fp_primitive(w,z,gn,i),b=lr_fp_primitive(w,z,gn,j);
  float dd=lr_fdot(a.dir,b.dir);float vm=dd*lr_fdot(a.grad,b.grad)+lr_fdot(a.dir,b.grad)*lr_fdot(b.dir,a.grad)-(2.f/3.f)*a.div*b.div;
  sum+=float(z.w)*(float(z.nu-r.p.nu)*vm+dd*a.val*b.adv);
  if(i>=12&&j>=12)sum+=gd*float(z.tc)*a.div*b.div+supg*float(z.tm)*a.adv*lr_fdot(a.dir,b.strong);
 }
 double v=double(sum);if(i<12||j<12)v+=lr_stab_cross(r,w,d,stab,i,j);d.A[i][j]=v;return true;
}
