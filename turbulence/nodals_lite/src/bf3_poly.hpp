// Exact polynomial Galerkin integration in augmented scalar-shape basis.
#include "bf3_poly_tables.hpp"
struct LRPolyPair {double M[3][3],conv;};
struct LRPolyData {V wind[8];LRPolyPair pair[8][8];};
AD int lr_shape(const Work&w,int i){return i<4?i:4+w.opp[i-4];}
// 0 = 1, 1..6 = lambda_a lambda_b in lexicographic order.
AD int lr_deriv(int s,int k){if(s<4)return s==k?0:-1;if(k==s-4)return -1;int a=-1,b=-1;for(int i=0;i<4;i++)if(i!=s-4&&i!=k){if(a<0)a=i;else b=i;}return a*(7-a)/2+b-a;}
AD void lr_wind(const Work&w,const LRData&d,int i,V&v){v={};if(i<4){for(int a=0;a<3;a++)v[a]=w.u[4*a+i];}else{int f=i-4;double alpha=0.;for(int j=0;j<12;j++)alpha+=d.coeff[f][j]*w.u[j];for(int a=0;a<3;a++)v[a]=alpha*w.f[f].n[a];}}
AD void lr_poly_pair(const Work&w,LRPolyData&p,int idx){int n=4+w.nf,i=idx/n,j=idx%n,si=lr_shape(w,i),sj=lr_shape(w,j);auto &out=p.pair[i][j];out={};double fi=si>=4?27.:1.,fj=sj>=4?27.:1.;
 for(int b=0;b<4;b++){int db=lr_deriv(sj,b);if(db<0)continue;double c=0.;for(int k=0;k<n;k++)c+=lr_conv_table((si*8+lr_shape(w,k))*7+db)*dot(p.wind[k],w.g.g[b]);out.conv+=c;
  for(int a=0;a<4;a++){int da=lr_deriv(si,a);if(da<0)continue;double v=0.;for(int k=0;k<4;k++)v+=lr_visc_table((da*7+db)*4+k)*w.nut[k];v*=w.g.vol*fi*fj;for(int x=0;x<3;x++)for(int y=0;y<3;y++)out.M[x][y]+=v*w.g.g[a][x]*w.g.g[b][y];}
 }out.conv*=w.g.vol*fj;
}
AD double lr_poly_entry(const Work&w,const LRPolyData&p,int i,int j){int si=i<12?i%4:4+i-12,sj=j<12?j%4:4+j-12;const auto &m=p.pair[si][sj];if(i<12&&j<12){int a=i/4,b=j/4;return (a==b?m.conv+m.M[0][0]+m.M[1][1]+m.M[2][2]:0.)+m.M[b][a]-2./3*m.M[a][b];}
 V a{},b{};if(i<12)a[i/4]=1.;else a=w.f[i-12].n;if(j<12)b[j/4]=1.;else b=w.f[j-12].n;double z=dot(a,b)*(m.conv+m.M[0][0]+m.M[1][1]+m.M[2][2]);for(int x=0;x<3;x++)for(int y=0;y<3;y++)z+=(b[x]*a[y]-2./3*a[x]*b[y])*m.M[x][y];return z;
}
