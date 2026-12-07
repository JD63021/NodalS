// NODALS_IMPLICIT_DEVIATORIC_VOLUME_V1
// Pure tetrahedron P1+BF3 momentum volume constitutive correction:
//    A_ij(a,b) += integral nu_eff [d_j phi_a d_i phi_b
//                         -(2/3) d_i phi_a d_j phi_b] dV.
// Together with the EXISTING scalar diffusion int nu_eff grad(phi_a).grad(phi_b)
// on A_ii this is exactly int 2 nu_eff dev(sym grad U):grad(V) dV.
// nu_eff is frozen at the current outer nonlinear iterate (Picard), not
// at a previous momentum iteration. No lagged correction is added to RHS.
// Same 24-point quadrature / local_sst provider as sst_mom_tet.

__device__ __forceinline__ void implicit_dev_tet_quadrature(
    std::uint64_t cell, const nodals_hxt1::Point*pts,
    const nodals_hxt1::TetConn*tc,const nodals_hxt1::TetVel*tv,
    const nodals_hxt1::TetGeom*tg,
    const Real*u0,const Real*u1,const Real*u2,
    const Real*k,const Real*omega,double radius,double nu,
    double kFloor,double omegaFloor,
    Real U[3][8],Real K[8],Real W[8],Real GP[24][8][3],Real NUW[24]){
  const int tid=(int)threadIdx.x;
  if(tid<8){
    const int a=tv[cell].g[tid];
    U[0][tid]=u0[a];U[1][tid]=u1[a];U[2][tid]=u2[a];
    K[tid]=k[a];W[tid]=omega[a];
  }
  __syncthreads();
  if(tid<24){
    double l[4]={hxt5a::h5_tet24_l0[tid],hxt5a::h5_tet24_l1[tid],
      hxt5a::h5_tet24_l2[tid],hxt5a::h5_tet24_l3[tid]};
    double ph[8],gr[8][3],gp[8][3];
    hxt2::tet_basis(l[0],l[1],l[2],l[3],ph,gr);
    hxt2::tet_phys_grad(gr,tg[cell],gp);
    Real gu[9]={},gk[3]={},gw[3]={},kv=Real(0),wv=Real(0);
    for(int a=0;a<8;++a){
      const Real pa=(Real)ph[a];kv+=K[a]*pa;wv+=W[a]*pa;
      for(int d=0;d<3;++d){
        const Real g=(Real)gp[a][d];GP[tid][a][d]=g;
        gk[d]+=K[a]*g;gw[d]+=W[a]*g;
        gu[d]+=U[0][a]*g;gu[3+d]+=U[1][a]*g;gu[6+d]+=U[2][a]*g;
      }
    }
    double x=0.,y=0.;
    for(int a=0;a<4;++a){const auto p=pts[tc[cell].v[a]];x+=l[a]*p.x;y+=l[a]*p.y;}
    hxt5c::tau_reconstruct(W,l,gp,(Real)omegaFloor,wv,gw);
    const auto ss=hxt5c::local_sst((Real)x,(Real)y,(Real)radius,(Real)nu,
      gu,kv,wv,gk,gw,(Real)kFloor,(Real)omegaFloor,hxt5c::stage20_distance(tc,(int)cell,l));
    NUW[tid]=((Real)nu+ss.nut)*(Real)(tg[cell].det*hxt5a::h5_tet24_w[tid]);
  }
  __syncthreads();
}

// Add the complete implicit cross-component contribution directly to the
// existing nine-block M3 CSR matrix (physical P1+BF3 basis BEFORE T/Tt).
__global__ void implicit_dev_tet_add_m3(
    const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,
    const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,
    const std::int32_t*slot,const Real*u0,const Real*u1,const Real*u2,
    const Real*k,const Real*omega,std::uint64_t nc,
    double radius,double nu,double kFloor,double omegaFloor,
    std::size_t nnz,Real*mat){
  const std::uint64_t cell=(std::uint64_t)blockIdx.x;
  if(cell>=nc)return;
  __shared__ Real U[3][8],K[8],W[8],GP[24][8][3],NUW[24];
  implicit_dev_tet_quadrature(cell,pts,tc,tv,tg,u0,u1,u2,k,omega,
      radius,nu,kFloor,omegaFloor,U,K,W,GP,NUW);
  for(int p=(int)threadIdx.x;p<64;p+=(int)blockDim.x){
    const int a=p/8,b=p%8;
    const std::int32_t loc=slot[cell*64ull+(std::size_t)p];
    for(int i=0;i<3;++i)for(int j=0;j<3;++j){
      double v=0.0;
      for(int q=0;q<24;++q){
        v+=(double)NUW[q]*((double)GP[q][a][j]*GP[q][b][i]
          -(2.0/3.0)*(double)GP[q][a][i]*GP[q][b][j]);
      }
      atomicAdd(mat+((std::size_t)i*3+j)*nnz+(std::size_t)loc,(Real)v);
    }
  }
}

// Identical quadrature applied without CSR storage for coupled FGMRES and
// full-op diagnostics. x is the physical (T-projected) BF3 velocity vector;
// y is the physical residual before applying T^t.
__global__ void implicit_dev_tet_apply(
    const nodals_hxt1::Point*pts,const nodals_hxt1::TetConn*tc,
    const nodals_hxt1::TetVel*tv,const nodals_hxt1::TetGeom*tg,
    const Real*u0,const Real*u1,const Real*u2,
    const Real*k,const Real*omega,std::uint64_t nc,
    double radius,double nu,double kFloor,double omegaFloor,
    int nv,const Real*x,Real*y){
  const std::uint64_t cell=(std::uint64_t)blockIdx.x;
  if(cell>=nc)return;
  __shared__ Real U[3][8],K[8],W[8],GP[24][8][3],NUW[24];
  implicit_dev_tet_quadrature(cell,pts,tc,tv,tg,u0,u1,u2,k,omega,
      radius,nu,kFloor,omegaFloor,U,K,W,GP,NUW);
  for(int a=(int)threadIdx.x;a<8;a+=(int)blockDim.x){
    double s[3]={};
    for(int b=0;b<8;++b){
      const int ib=tv[cell].g[b];
      const double xb[3]={double(x[ib]),double(x[(std::size_t)nv+ib]),
                           double(x[2*(std::size_t)nv+ib])};
      for(int i=0;i<3;++i)for(int j=0;j<3;++j){
        double coeff=0.0;
        for(int q=0;q<24;++q){
          coeff+=(double)NUW[q]*((double)GP[q][a][j]*GP[q][b][i]
            -(2.0/3.0)*(double)GP[q][a][i]*GP[q][b][j]);
        }
        s[i]+=coeff*xb[j];
      }
    }
    const int ia=tv[cell].g[a];
    for(int i=0;i<3;++i)atomicAdd(y+(std::size_t)i*nv+ia,(Real)s[i]);
  }
}


// NODALS_FULL_GRAD_DIV_V1: constant kinematic gamma [m^2/s].
// Exact on affine tets: degree-4 integrand, 24-point tetrahedron rule.
// Full physical BF3 divergence, no P0 projection and no pressure RHS change.
__device__ __forceinline__ void full_gd_qgrad(
    int q,const nodals_hxt1::TetGeom& geom,double gp[8][3]){
  double ph[8],gr[8][3];
  hxt2::tet_basis(hxt5a::h5_tet24_l0[q],hxt5a::h5_tet24_l1[q],
    hxt5a::h5_tet24_l2[q],hxt5a::h5_tet24_l3[q],ph,gr);
  hxt2::tet_phys_grad(gr,geom,gp);
}
__global__ void full_gd_add_m3(const nodals_hxt1::TetGeom*tg,
    const std::int32_t*slot,std::uint64_t nc,std::size_t nnz,
    double gamma,Real*mat){
  const std::uint64_t c=blockIdx.x;if(c>=nc)return;
  __shared__ double G[24][8][3],W[24];
  const int q=threadIdx.x;
  if(q<24){full_gd_qgrad(q,tg[c],G[q]);
    W[q]=gamma*tg[c].det*hxt5a::h5_tet24_w[q];}
  __syncthreads();
  for(int p=threadIdx.x;p<64;p+=blockDim.x){
    const int a=p/8,b=p%8;
    const std::size_t loc=(std::size_t)slot[c*64ull+p];
    for(int i=0;i<3;++i)for(int j=0;j<3;++j){
      double z=0.;for(int k=0;k<24;++k)z+=W[k]*G[k][a][i]*G[k][b][j];
      atomicAdd(mat+((std::size_t)i*3+j)*nnz+loc,(Real)z);
    }
  }
}
// Independent quadrature action on physical coefficients, before T^t.
__global__ void full_gd_apply(const nodals_hxt1::TetVel*tv,
    const nodals_hxt1::TetGeom*tg,std::uint64_t nc,int nv,
    double gamma,const Real*x,Real*y){
  const std::uint64_t c=blockIdx.x;if(c>=nc)return;
  __shared__ double G[24][8][3],WD[24];
  const int q=threadIdx.x;
  if(q<24){full_gd_qgrad(q,tg[c],G[q]);double div=0.;
    for(int a=0;a<8;++a)for(int j=0;j<3;++j)
      div+=(double)x[(std::size_t)j*nv+tv[c].g[a]]*G[q][a][j];
    WD[q]=gamma*tg[c].det*hxt5a::h5_tet24_w[q]*div;
  }
  __syncthreads();
  for(int p=threadIdx.x;p<24;p+=blockDim.x){
    const int a=p/3,i=p%3;double z=0.;
    for(int k=0;k<24;++k)z+=WD[k]*G[k][a][i];
    atomicAdd(y+(std::size_t)i*nv+tv[c].g[a],(Real)z);
  }
}
// Quadrature-based divergence energy. stats: volume, full integral,
// cell-mean integral, intra-cell fluctuation integral, signed volume flux.
__global__ void full_gd_audit(const nodals_hxt1::TetVel*tv,
    const nodals_hxt1::TetGeom*tg,std::uint64_t nc,
    const Real*u0,const Real*u1,const Real*u2,double*stats,const unsigned char*wallMask){
  const std::uint64_t c=blockIdx.x;if(c>=nc)return;
  __shared__ double W[24],D[24];
  const int q=threadIdx.x;
  if(q<24){double G[8][3];full_gd_qgrad(q,tg[c],G);double div=0.;
    for(int a=0;a<8;++a){const int g=tv[c].g[a];
      div+=(double)u0[g]*G[a][0]+(double)u1[g]*G[a][1]+(double)u2[g]*G[a][2];}
    W[q]=tg[c].det*hxt5a::h5_tet24_w[q];D[q]=div;
  }
  __syncthreads();
  if(q==0){double vol=0.,s=0.,ss=0.,fluct=0.;
    for(int k=0;k<24;++k){vol+=W[k];s+=W[k]*D[k];ss+=W[k]*D[k]*D[k];}
    const double mean=s/vol;
    for(int k=0;k<24;++k){const double d=D[k]-mean;fluct+=W[k]*d*d;}
    atomicAdd(stats,vol);atomicAdd(stats+1,ss);atomicAdd(stats+2,s*mean);
    atomicAdd(stats+3,fluct);atomicAdd(stats+4,s);
    if(wallMask){double*region=stats+(wallMask[c]?5:10);
      atomicAdd(region,vol);atomicAdd(region+1,ss);atomicAdd(region+2,s*mean);
      atomicAdd(region+3,fluct);atomicAdd(region+4,s);}

  }
}

// Extra implicit centered-divergence penalty, physical BF3 only, before T/Tt.
__global__ void wall_bf3_subcell_add_m3(const int*ids,const double*gram,
    const std::int32_t*slot,std::size_t nnz,double gamma,Real*mat){
  const int w=blockIdx.x,c=ids[w];
  for(int k=threadIdx.x;k<144;k+=blockDim.x){
    const int p=k/12,r=k%12,a=4+p/3,b=4+r/3,i=p%3,j=r%3;
    const std::size_t loc=(std::size_t)slot[(std::size_t)c*64+a*8+b];
    atomicAdd(mat+((std::size_t)i*3+j)*nnz+loc,(Real)(gamma*gram[(std::size_t)w*144+k]));
  }
}
__global__ void wall_bf3_subcell_apply(const int*ids,const double*gram,
    const nodals_hxt1::TetVel*tv,int nv,double gamma,const Real*x,Real*y){
  const int w=blockIdx.x,c=ids[w];
  for(int p=threadIdx.x;p<12;p+=blockDim.x){
    double z=0.;for(int r=0;r<12;++r)
      z+=gram[(std::size_t)w*144+p*12+r]*(double)x[(std::size_t)(r%3)*nv+tv[c].g[4+r/3]];
    atomicAdd(y+(std::size_t)(p%3)*nv+tv[c].g[4+p/3],(Real)(gamma*z));
  }
}
