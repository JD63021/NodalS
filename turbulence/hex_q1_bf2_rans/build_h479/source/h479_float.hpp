#pragma once
// Only preconditioner mirrors and work vectors use FP32. The owning Mat and MG
// objects, physical matvec, Galerkin refresh, coarse Cholesky and PCG remain FP64.
KERNEL void h479_cast(int n,const double*in,float*out,int*err,bool positive){IDX {float v=float(in[i]);out[i]=v;if(err&&(!finite23(double(v))||(positive&&!(v>0))||(in[i]!=0.&&v==0.f)))fail(err);}}
KERNEL void h479_widen(int n,const float*in,double*out){IDX {out[i]=double(in[i]);}}
struct H479View{const int*r,*c;const float*v;};
struct H479Mat{const Mat& ref;Buf<float>v,d;H479Mat(const Mat&m):ref(m),v(m.v.n),d(m.d.n){} H479View view()const{return {ref.r.p,ref.c.p,v.p};}void refresh(int*err){RUN(h479_cast,v.n,ref.v.p,v.p,err,false);RUN(h479_cast,d.n,ref.d.p,d.p,err,true);}};
KERNEL void h479_mv(int n,H479View a,const float*x,float*y,float alpha,float beta){IDX {float s=0.f;for(int k=a.r[i];k<a.r[i+1];k++)s+=a.v[k]*x[a.c[k]];y[i]=alpha*s+(beta==0.f?0.f:beta*y[i]);}}
KERNEL void h479_jac(int n,float*x,const float*r,const float*d,float w){IDX {x[i]+=w*r[i]/d[i];}}
KERNEL void h479_gs(int n,const int*ids,H479View a,const float*d,const float*b,float*x){IDX {int r=ids[i];float s=b[r];for(int k=a.r[r];k<a.r[r+1];k++)s-=a.v[k]*x[a.c[k]];x[r]+=s/d[r];}}
KERNEL void h479_block(int n,const int*ids,int np,H479View a,const float*inv,const float*b,float*x,float damp){IDX {int j=ids[i];float rr[3]={},dx[3]={};for(int d=0;d<3;d++){int row=j+d*np;rr[d]=b[row];for(int k=a.r[row];k<a.r[row+1];k++)rr[d]-=a.v[k]*x[a.c[k]];}for(int d=0;d<3;d++)for(int e=0;e<3;e++)dx[d]+=inv[9*j+3*d+e]*rr[e];for(int d=0;d<3;d++)x[j+d*np]+=damp*dx[d];}}
struct H479MG {
 MG& ref;H479Mat A;Buf<float>rhs,x,r;std::unique_ptr<H479Mat>P,R;std::unique_ptr<H479MG> child;
 H479MG(MG&m):ref(m),A(m.A),rhs(m.A.pat.n),x(rhs.n),r(rhs.n){if(m.child){P=std::make_unique<H479Mat>(*m.P);R=std::make_unique<H479Mat>(*m.R);child=std::make_unique<H479MG>(*m.child);}}
 void refresh(int*err,bool transfers){A.refresh(err);if(child){if(transfers){P->refresh(err);R->refresh(err);}child->refresh(err,transfers);}}
 void sweep(bool back){const auto&c=*ref.colors;int nc=c.off.size()-1;for(int i=0;i<nc;i++){int j=back?nc-1-i:i;RUN(h479_gs,c.off[j+1]-c.off[j],c.ids->p+c.off[j],A.view(),A.d.p,rhs.p,x.p);}}
 void cycle(bool jac,const std::vector<double>&omega,int l=0){if(!child){RUN(h479_widen,rhs.n,rhs.p,ref.rhs.p);RUN(coarse23_k,1,rhs.n,ref.L.p,ref.rhs.p,ref.x.p);RUN(h479_cast,x.n,ref.x.p,x.p,nullptr,false);return;}
 x.zero();if(jac){RUN(h479_jac,x.n,x.p,rhs.p,A.d.p,float(omega[l]));}else sweep(false);
 r.copy(rhs);RUN(h479_mv,r.n,A.view(),x.p,r.p,-1.f,1.f);RUN(h479_mv,child->rhs.n,R->view(),r.p,child->rhs.p,1.f,0.f);child->cycle(jac,omega,l+1);RUN(h479_mv,x.n,P->view(),child->x.p,x.p,1.f,1.f);
 if(jac){r.copy(rhs);RUN(h479_mv,r.n,A.view(),x.p,r.p,-1.f,1.f);RUN(h479_jac,x.n,x.p,r.p,A.d.p,float(omega[l]));}else sweep(true);
 }
 void one(const double*b,double*out,bool jac,const std::vector<double>&omega){RUN(h479_cast,rhs.n,b,rhs.p,nullptr,false);cycle(jac,omega);RUN(h479_widen,x.n,x.p,out);}
};
struct H479Momentum{H479Mat A;Buf<float>inv,rhs,x;H479Momentum(Mat&m,int np):A(m),inv(9*np),rhs(3*np),x(3*np){}void refresh(const Buf<double>&block,int*err){A.refresh(err);RUN(h479_cast,inv.n,block.p,inv.p,err,false);}};
