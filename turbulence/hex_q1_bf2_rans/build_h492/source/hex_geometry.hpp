#pragma once
#include <cmath>
#ifdef __CUDACC__
#define HX_HD __host__ __device__
#else
#define HX_HD
#endif
namespace hx {
struct V { double x[3]; HX_HD double& operator[](int i){return x[i];} HX_HD double operator[](int i)const{return x[i];} };
HX_HD inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
HX_HD inline V cross(V a,V b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
struct Q {double N[8],J[3][3],I[3][3],H[8][3][3],det,metric[3][3],metric2,g2row,g2col; V grad[8],x;};
HX_HD inline bool geometry(const V X[8],V r,Q& q){
 const int s[8][3]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
 q=Q{}; double rg[8][3]={},rh[8][3][3]={},gh[3][3][3]={};
 for(int i=0;i<8;i++){
  double t[3];for(int a=0;a<3;a++)t[a]=1+s[i][a]*r[a];
  q.N[i]=t[0]*t[1]*t[2]/8;
  for(int a=0;a<3;a++){rg[i][a]=s[i][a]*t[(a+1)%3]*t[(a+2)%3]/8;for(int b=0;b<3;b++)if(a!=b)rh[i][a][b]=s[i][a]*s[i][b]*t[3-a-b]/8;}
  for(int d=0;d<3;d++){q.x[d]+=q.N[i]*X[i][d];for(int a=0;a<3;a++){q.J[d][a]+=X[i][d]*rg[i][a];for(int b=0;b<3;b++)gh[d][a][b]+=X[i][d]*rh[i][a][b];}}
 }
 V j[3];for(int a=0;a<3;a++)for(int d=0;d<3;d++)j[a][d]=q.J[d][a];
 q.det=dot(j[0],cross(j[1],j[2]));if(!(q.det>0))return false;
 for(int a=0;a<3;a++){V c=cross(j[(a+1)%3],j[(a+2)%3]);for(int d=0;d<3;d++)q.I[a][d]=c[d]/q.det;}
 for(int i=0;i<8;i++){
  for(int d=0;d<3;d++)for(int a=0;a<3;a++)q.grad[i][d]+=rg[i][a]*q.I[a][d];
  double corr[3][3];for(int a=0;a<3;a++)for(int b=0;b<3;b++){corr[a][b]=rh[i][a][b];for(int d=0;d<3;d++)corr[a][b]-=q.grad[i][d]*gh[d][a][b];}
  for(int d=0;d<3;d++)for(int f=0;f<3;f++)for(int a=0;a<3;a++)for(int b=0;b<3;b++)q.H[i][d][f]+=q.I[a][d]*corr[a][b]*q.I[b][f];
 }
 for(int a=0;a<3;a++){double row=0,col=0;for(int b=0;b<3;b++){row+=q.I[a][b];col+=q.I[b][a];for(int k=0;k<3;k++)q.metric[a][b]+=q.I[k][a]*q.I[k][b];q.metric2+=q.metric[a][b]*q.metric[a][b];}q.g2row+=row*row;q.g2col+=col*col;}
 return true;
}
HX_HD inline void stabilization(const Q&q,V w,double nu,bool rowsum_control,double& tm,double& tc){double s=36*nu*nu*q.metric2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)s+=w[a]*q.metric[a][b]*w[b];tm=1/sqrt(s);tc=1/(tm*(rowsum_control?q.g2row:q.g2col));}
}
