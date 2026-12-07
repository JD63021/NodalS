// Stage22D4I1: Exact wall-face MEAN flux constraint for TET P1+BF3.
// On each affine triangle, b_f = 27 l1*l2*l3 and <b_f> = 9/20.
// Face BF3 coefficients are globally independent and shared vertex P1
// coefficients are left free.  This is a TRUE Galerkin elimination:
//    u = T x,   A_red x = T^T A T x,   rhs_red = T^T rhs.
// x carries a redundant normal bubble coordinate, fixed to zero with Q.
// Included inside hxt5d namespace; uses existing TetFacePlan, TetVel.

__global__ void s22d4i_T_apply_raw(int nf,const hxt5b::TetFacePlan*faces,
 const nodals_hxt1::TetVel*tv,Real*ux,Real*uy,Real*uz){
 const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(i>=nf)return;
 const auto f=faces[i];const auto t=tv[f.cell];
 const int b=t.g[4+(int)f.lf];
 const double nx=f.n[0],ny=f.n[1],nz=f.n[2];
 double sn=0.;
 for(int a=0;a<3;++a){
   const int j=t.g[hxt2::c_tet_face[(int)f.lf][a]];
   sn+=nx*(double)ux[j]+ny*(double)uy[j]+nz*(double)uz[j];
 }
 const double bn=nx*(double)ux[b]+ny*(double)uy[b]+nz*(double)uz[b];
 const double delta=-bn-(20./27.)*sn;
 ux[b]=(Real)((double)ux[b]+nx*delta);
 uy[b]=(Real)((double)uy[b]+ny*delta);
 uz[b]=(Real)((double)uz[b]+nz*delta);
}

// Q removes only redundant BF3-normal coordinates in PARAMETER space.
__global__ void s22d4i_Q_apply_raw(int nf,const hxt5b::TetFacePlan*faces,
 const nodals_hxt1::TetVel*tv,Real*ux,Real*uy,Real*uz){
 const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(i>=nf)return;
 const auto f=faces[i];const int b=tv[f.cell].g[4+(int)f.lf];
 const double nx=f.n[0],ny=f.n[1],nz=f.n[2];
 const double bn=nx*(double)ux[b]+ny*(double)uy[b]+nz*(double)uz[b];
 ux[b]=(Real)((double)ux[b]-nx*bn);
 uy[b]=(Real)((double)uy[b]-ny*bn);
 uz[b]=(Real)((double)uz[b]-nz*bn);
}

// T^T acts on momentum TEST functions. Bubble-normal is eliminated,
// and its residual force is transferred to the three P1 vertex residuals.
// Each wall-bubble DOF is unique; P1 nodes can be shared and use atomics.
__global__ void s22d4i_Tt_apply_raw(int nf,const hxt5b::TetFacePlan*faces,
 const nodals_hxt1::TetVel*tv,Real*yx,Real*yy,Real*yz){
 const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(i>=nf)return;
 const auto f=faces[i];const auto t=tv[f.cell];
 const int b=t.g[4+(int)f.lf];
 const double nx=f.n[0],ny=f.n[1],nz=f.n[2];
 const double bn=nx*(double)yx[b]+ny*(double)yy[b]+nz*(double)yz[b];
 yx[b]=(Real)((double)yx[b]-nx*bn);
 yy[b]=(Real)((double)yy[b]-ny*bn);
 yz[b]=(Real)((double)yz[b]-nz*bn);
 const double coeff=-(20./27.)*bn;
 for(int a=0;a<3;++a){
   const int j=t.g[hxt2::c_tet_face[(int)f.lf][a]];
   atomicAdd(yx+j,(Real)(coeff*nx));
   atomicAdd(yy+j,(Real)(coeff*ny));
   atomicAdd(yz+j,(Real)(coeff*nz));
 }
}

// Optional global nodal restriction. The existing BF3 kernels remain unchanged.
// One solver instance per native process, default stream orders P -> T and Tt -> P.
static const nodal_tangency::Projector* nodalTangencyP=nullptr;
static int nodalTangencyNv=0;
__global__ void nodal_tangency_vec(int n,const nodal_tangency::Projector* P,Real*x,Real*y,Real*z){
 int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(i>=n||!P[i].rank)return;
 const auto p=P[i];const double v[3]={double(x[i]),double(y[i]),double(z[i])};
 double w[3]={};for(int a=0;a<3;++a)for(int b=0;b<3;++b)w[a]+=p.p[3*a+b]*v[b];
 x[i]=(Real)w[0];y[i]=(Real)w[1];z[i]=(Real)w[2];
}
inline void nodal_tangency_project(Real*x,Real*y,Real*z){
 if(nodalTangencyP)nodal_tangency_vec<<<(nodalTangencyNv+255)/256,256>>>(nodalTangencyNv,nodalTangencyP,x,y,z);
}
inline void s22d4i_T_apply(int nf,const hxt5b::TetFacePlan*f,const nodals_hxt1::TetVel*tv,Real*x,Real*y,Real*z){
 nodal_tangency_project(x,y,z);s22d4i_T_apply_raw<<<(nf+255)/256,256>>>(nf,f,tv,x,y,z);
}
inline void s22d4i_Tt_apply(int nf,const hxt5b::TetFacePlan*f,const nodals_hxt1::TetVel*tv,Real*x,Real*y,Real*z){
 s22d4i_Tt_apply_raw<<<(nf+255)/256,256>>>(nf,f,tv,x,y,z);nodal_tangency_project(x,y,z);
}
inline void s22d4i_Q_apply(int nf,const hxt5b::TetFacePlan*f,const nodals_hxt1::TetVel*tv,Real*x,Real*y,Real*z){
 s22d4i_Q_apply_raw<<<(nf+255)/256,256>>>(nf,f,tv,x,y,z);nodal_tangency_project(x,y,z);
}
// One thread per scalar CSR row; disjoint entries; only wall-incident blocks changed.
// Add numerical null-direction completion on nodal diagonals only. Existing Vanka
// still completes the separate wall-bubble null coordinate locally.
__global__ void nodal_tangency_csr(int nv,int npv,const nodal_tangency::Projector*P,
 const std::int64_t*row,const std::int32_t*col,std::size_t nnz,Real*k){
 const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(i>=nv)return;
 const bool pi=i<npv&&P[i].rank;
 for(auto q=row[i];q<row[i+1];++q){const int j=col[q];const bool pj=j<npv&&P[j].rank;
  if(!pi&&!pj)continue;double a[3][3],b[3][3]={},c[3][3]={};
  for(int r=0;r<3;++r)for(int d=0;d<3;++d)a[r][d]=double(k[((std::size_t)r*3+d)*nnz+q]);
  for(int r=0;r<3;++r)for(int d=0;d<3;++d){if(pj){for(int h=0;h<3;++h)b[r][d]+=a[r][h]*P[j].p[3*h+d];}else b[r][d]=a[r][d];}
  for(int r=0;r<3;++r)for(int d=0;d<3;++d){if(pi){for(int h=0;h<3;++h)c[r][d]+=P[i].p[3*r+h]*b[h][d];}else c[r][d]=b[r][d];}
  if(i==j&&pi){double scale=1e-20;for(int d=0;d<3;++d)scale=fmax(scale,fabs(a[d][d]));
   for(int r=0;r<3;++r)for(int d=0;d<3;++d)c[r][d]+=scale*((r==d?1.:0.)-P[i].p[3*r+d]);}
  for(int r=0;r<3;++r)for(int d=0;d<3;++d)k[((std::size_t)r*3+d)*nnz+q]=(Real)c[r][d];
 }
}
// Audit uses actual physical coefficients after T; exact face means and nodal trace.
__global__ void nodal_tangency_audit(int nf,const hxt5b::TetFacePlan*faces,const nodals_hxt1::TetVel*tv,
 const nodal_tangency::Projector*P,const Real*x,const Real*y,const Real*z,double*stats){
 int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);if(i>=nf)return;const auto f=faces[i];const auto t=tv[f.cell];
 double sum=0.,sq=0.,nodal=0.,actual=0.;for(int a=0;a<3;++a){const int j=t.g[hxt2::c_tet_face[(int)f.lf][a]];
  const double v[3]={double(x[j]),double(y[j]),double(z[j])};double sn=0.,av=0.;for(int d=0;d<3;++d){sn+=f.n[d]*v[d];if(P)av+=P[j].n[d]*v[d];}
  sum+=sn;sq+=sn*sn;actual=fmax(actual,fabs(sn));nodal=fmax(nodal,fabs(av));}
 const int b=t.g[4+(int)f.lf];const double bn=f.n[0]*x[b]+f.n[1]*y[b]+f.n[2]*z[b];
 // Nonnegative doubles ordered as unsigned integer bits.
 atomicMax((unsigned long long*)(stats+0),__double_as_longlong(nodal));
 atomicMax((unsigned long long*)(stats+1),__double_as_longlong(actual));
 atomicMax((unsigned long long*)(stats+2),__double_as_longlong(fabs(sum/3.+.45*bn)));
 const double rms2=(sq+sum*sum)/12.+.3*bn*sum+(729./2520.)*bn*bn;
 atomicAdd(stats+3,f.area*fmax(0.,rms2));atomicAdd(stats+4,f.area);
}
