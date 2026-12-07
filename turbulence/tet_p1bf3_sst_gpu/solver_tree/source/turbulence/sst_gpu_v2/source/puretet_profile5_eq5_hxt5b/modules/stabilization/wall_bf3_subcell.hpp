#pragma once
#include <cmath>
#include <vector>
#include <stdexcept>
namespace nodals_wall_bf3 {
// Exact tetrahedral covariance of distinct barycentric pairs. Physical
// BF3 DOF order: 3*face+component, face opposite local vertex.
inline void gram(const double* I,double volume,double* out){
  if(!(volume>0.)||!std::isfinite(volume))throw std::runtime_error("wall BF3 invalid volume");
  const int pair[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
  double g[4][3],C[12][6]={},Q[6][6];
  for(int d=0;d<3;++d){g[0][d]=0.;for(int i=1;i<4;++i){g[i][d]=I[3*(i-1)+d];g[0][d]-=g[i][d];}}
  for(int a=0;a<4;++a)for(int k=0;k<6;++k){
    const int i=pair[k][0],j=pair[k][1];if(i==a||j==a)continue;
    for(int d=0;d<3;++d)C[3*a+d][k]=27.*g[6-a-i-j][d];
  }
  for(int k=0;k<6;++k)for(int l=0;l<6;++l){
    int overlap=0;for(int i:pair[k])for(int j:pair[l])overlap+=(i==j);
    Q[k][l]=(1<<overlap)/840.-1./400.;
  }
  for(int p=0;p<12;++p)for(int r=p;r<12;++r){
    double z=0.;for(int k=0;k<6;++k)for(int l=0;l<6;++l)z+=C[p][k]*Q[k][l]*C[r][l];
    z*=volume;if(!std::isfinite(z))throw std::runtime_error("wall BF3 nonfinite Gram");
    out[12*p+r]=out[12*r+p]=z;
  }
}
// Same wall-vertex tetrahedron union as WCIP.
template<class Mesh,class Walls> inline void select(const Mesh&M,const Walls&walls,std::vector<int>&ids,std::vector<unsigned char>&mask){
  std::vector<unsigned char> wallnode(M.points.size(),0);
  for(const auto&w:walls){const auto&t=M.tets.at(w.cell);
    if(w.lf<0||w.lf>=4)throw std::runtime_error("wall BF3 invalid local face");
    for(int a=0;a<4;++a)if(a!=w.lf)wallnode.at(t.v[a])=1;
  }
  mask.assign(M.tets.size(),0);ids.clear();
  for(std::size_t c=0;c<M.tets.size();++c){
    for(int a=0;a<4;++a)mask[c]|=wallnode.at(M.tets[c].v[a]);
    if(mask[c])ids.push_back(static_cast<int>(c));
  }
}
}
