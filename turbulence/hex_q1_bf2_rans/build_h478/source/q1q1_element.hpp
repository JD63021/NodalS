#pragma once
#include "hex_geometry.hpp"
namespace hx {
// local component-major [u0..u7,v0..v7,w0..w7,p0..p7].
struct Local{double H[32][32]={},B[8][24]={},rhs[32]={};};
HX_HD inline void volume(Local& L,const Q&q,const V wind,double nu,double weight,bool rowsum_control,V force={{0,0,0}}){
 double tm,tc;stabilization(q,wind,nu,rowsum_control,tm,tc);
 for(int i=0;i<8;i++){
  L.rhs[24+i]-=weight*tm*dot(q.grad[i],force);
  for(int a=0;a<3;a++)L.rhs[8*a+i]+=weight*q.N[i]*force[a];
  for(int j=0;j<8;j++){
   double adv=dot(wind,q.grad[j]),lap=q.H[j][0][0]+q.H[j][1][1]+q.H[j][2][2];
   L.H[24+i][24+j]-=weight*tm*dot(q.grad[i],q.grad[j]);
   for(int c=0;c<3;c++){
    double b=-weight*q.N[i]*q.grad[j][c];L.B[i][8*c+j]+=b;L.H[24+i][8*c+j]+=b;L.H[8*c+j][24+i]+=b;
    double e=0;for(int a=0;a<3;a++){
     double r=-(nu/3)*q.H[j][a][c]+(a==c?adv-nu*lap:0);e+=q.grad[i][a]*r;
     double A=nu*(q.grad[i][c]*q.grad[j][a]-(2./3)*q.grad[i][a]*q.grad[j][c]) +tc*q.grad[i][a]*q.grad[j][c];
     if(a==c)A+=nu*dot(q.grad[i],q.grad[j])+q.N[i]*adv;
     L.H[8*a+i][8*c+j]+=weight*A;
    }L.H[24+i][8*c+j]-=weight*tm*e;
   }
  }
 }
}
HX_HD inline double traction(const Q&q,int j,int a,int c,V n){return (a==c?dot(q.grad[j],n):0)+n[c]*q.grad[j][a]-(2./3)*n[a]*q.grad[j][c];}
HX_HD inline void inlet(Local&L,const Q&q,V n,V ud,double nu,double weight){
 double beta=fmax(0.,-dot(ud,n));
 for(int i=0;i<8;i++){
  L.rhs[24+i]+=weight*q.N[i]*dot(ud,n);
  for(int a=0;a<3;a++){
   double t=0;for(int c=0;c<3;c++)t+=traction(q,i,c,a,n)*ud[c];
   L.rhs[8*a+i]+=weight*(beta*q.N[i]*ud[a]+nu*t);
  }
  for(int j=0;j<8;j++)for(int c=0;c<3;c++){
   double b=weight*q.N[i]*q.N[j]*n[c];L.B[i][8*c+j]+=b;L.H[24+i][8*c+j]+=b;L.H[8*c+j][24+i]+=b;
   for(int a=0;a<3;a++)L.H[8*a+i][8*c+j]+=weight*(nu*(q.N[j]*traction(q,i,c,a,n)-q.N[i]*traction(q,j,a,c,n))+(a==c?beta*q.N[i]*q.N[j]:0));
  }
 }
}
}
