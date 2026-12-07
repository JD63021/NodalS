#pragma once
// Persistent right-preconditioned FGMRES(12), warm-start true residual drop.
struct Krylov44 {
 static constexpr int restart=12;
 Buf<double> r,t,sum; std::vector<std::unique_ptr<Buf<double>>> Vv,Z;
 explicit Krylov44(int n):r(n),t(n),sum(1){for(int i=0;i<=restart;i++){Vv.emplace_back(new Buf<double>(n));if(i<restart)Z.emplace_back(new Buf<double>(n));}}
 double residual(Mat&A,const Buf<double>&b,const Buf<double>&x){r.copy(b);mv(A,x,r,-1,1);return norm(r,sum);}
 std::pair<int,double> solve(Mat&A,Coloring&color,const Buf<double>&b,Buf<double>&x,double goal,int maxit,double damp){
  double res=residual(A,b,x);int its=0;
  while(res>goal&&its<maxit){
   RUN(scale3,x.n,Vv[0]->p,r.p,1/res);double H[13][12]={},cs[12]={},sn[12]={},g[13]={};g[0]=res;int m=0;
   for(int j=0;j<restart&&its<maxit;j++){
    Z[j]->zero();sweep(A,color,*Vv[j],*Z[j],false,damp);sweep(A,color,*Vv[j],*Z[j],true,damp);mv(A,*Z[j],t);
    for(int i=0;i<=j;i++){H[i][j]=inner3(t,*Vv[i],sum);RUN(axpy23_k,x.n,t.p,Vv[i]->p,-H[i][j]);}
    H[j+1][j]=norm(t,sum);double sub=H[j+1][j];if(sub>1e-30)RUN(scale3,x.n,Vv[j+1]->p,t.p,1/sub);
    for(int i=0;i<j;i++){double a=H[i][j],d=H[i+1][j];H[i][j]=cs[i]*a+sn[i]*d;H[i+1][j]=-sn[i]*a+cs[i]*d;}
    double h=hypot(H[j][j],H[j+1][j]);if(!(h>1e-30)||!std::isfinite(h))throw std::runtime_error("FGMRES breakdown");cs[j]=H[j][j]/h;sn[j]=H[j+1][j]/h;H[j][j]=h;H[j+1][j]=0;g[j+1]=-sn[j]*g[j];g[j]*=cs[j];its++;m=j+1;if(fabs(g[j+1])<=goal||sub<=1e-30)break;
   }
   double y[12]={};for(int i=m-1;i>=0;i--){y[i]=g[i];for(int j=i+1;j<m;j++)y[i]-=H[i][j]*y[j];y[i]/=H[i][i];}for(int j=0;j<m;j++)RUN(axpy23_k,x.n,x.p,Z[j]->p,y[j]);res=residual(A,b,x);if(!std::isfinite(res))throw std::runtime_error("FGMRES nonfinite residual");
  }return {its,res};
 }
};
