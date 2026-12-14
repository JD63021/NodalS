// Same 27-point stabilization quadrature, shared weighted bubble moments.
struct LRStabData {double advb[4][4],divb[4],badv[4];V advstrong[4][4],strong[4];};
AD void lr_stab_moment(const Work&w,const LRData&d,LRStabData&s,int k){int f=k/4,i=k%4;double ab=0.,db=0.,ba=0.;V as{},bs{};V n=w.f[f].n;
 for(int q=0;q<27;q++){const auto&z=d.q[q];const auto&b=z.b[f];ab+=z.tm*z.adv[i]*b.adv;for(int a=0;a<3;a++)as[a]+=z.tm*z.adv[i]*b.strong[a];if(i==0){db+=z.tc*dot(n,b.grad);ba+=z.tm*b.adv;for(int a=0;a<3;a++)bs[a]+=z.tm*b.strong[a];}}
 s.advb[f][i]=ab;s.advstrong[f][i]=as;if(i==0){s.divb[f]=db;s.badv[f]=ba;s.strong[f]=bs;}
}
AD double lr_stab_cross(Request r,const Work&w,const LRData&d,const LRStabData&s,int i,int j){
 if(i<12){int a=i/4,k=i%4,f=j-12;return r.p.gd*w.g.g[k][a]*s.divb[f]+r.p.supg*s.advstrong[f][k][a];}
 int f=i-12,b=j/4,k=j%4;V n=w.f[f].n;double strong=0.;for(int a=0;a<3;a++)strong+=n[a]*moment_viscstrong(d.m,w.g.g[k],a,b);return r.p.gd*s.divb[f]*w.g.g[k][b]+r.p.supg*(n[b]*s.advb[f][k]+strong*s.badv[f]);
}
