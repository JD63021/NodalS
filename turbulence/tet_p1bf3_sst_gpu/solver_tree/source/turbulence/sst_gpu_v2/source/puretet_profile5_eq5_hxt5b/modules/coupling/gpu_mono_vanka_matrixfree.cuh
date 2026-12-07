// NODALS_MF_VANKA_FP32_20261116
// INCLUDED INSIDE namespace nodals_gpu_mono, after local_gmres_fixed.
// Exact restriction of the existing M3 CSR/B to a tetrahedral 25x25 patch;
// coefficients rounded to FP32 on demand, no patch matrix or factor stored.
// FP32 patch algebra and Krylov vectors; FP64 Krylov scalar reductions for stability.
// Deliberately do NOT assemble another operator or change global Schur/AMG.
struct MFVankaPatchFP32 {
  int c, nv, pin;
  std::size_t nnz;
  const std::int32_t* slots;
  const Real* k;
  const Real *sx=nullptr,*sy=nullptr,*sz=nullptr,*sd=nullptr;
  const int*sm=nullptr;std::size_t sActive=0;
  __device__ Real coeff(int d,int e,std::size_t q)const{
    if(sm)return hxt5d::m3_struct_fetch(d,e,q,sx,sy,sz,sm,sd,sActive);
    return k[((std::size_t)d*3+e)*nnz+q];
  }
  int g[8];
  unsigned char active[V];
  float b[V], wallScale[8];
  Real normal[8][3];

  __device__ bool initialize(int cell,int nVel,int pinned,std::size_t nNnz,
      const nodals_hxt1::TetVel* tv,const std::int32_t* tSlots,
      const Real* matrix,const std::int64_t* bRow,const std::int32_t* bCol,
      const Real* bx,const Real* by,const Real* bz,
      const unsigned char* maskXY,const unsigned char* maskZ,
      const int* faceByBubble,const hxt5b::TetFacePlan* faces,
      const Real* x0,const Real* x1,const Real* x2,
      const int* map,const Real* corrections,std::size_t ncor){
    sx=x0;sy=x1;sz=x2;sm=map;sd=corrections;sActive=ncor;
    c=cell;nv=nVel;pin=pinned;nnz=nNnz;slots=tSlots;k=matrix;
    const auto t=tv[c];
    for(int a=0;a<8;++a){
      g[a]=t.g[a];wallScale[a]=0.f;
      for(int d=0;d<3;++d){
        const int i=3*a+d;
        active[i]=(unsigned char)((d==2?maskZ[g[a]]:maskXY[g[a]])==0);
        b[i]=0.f;normal[a][d]=0.f;
      }
      const int faceId=faceByBubble[g[a]];
      if(faceId>=0){
        const auto face=faces[faceId];
        const int z=slots[(std::size_t)c*64u+a*8+a];
        if(z<0 || (std::size_t)z>=nnz)return false;
        double scale=1.e-20;
        for(int d=0;d<3;++d){
          const float diag=(float)coeff(d,d,(std::size_t)z);
          if(!isfinite((double)diag))return false;
          scale=fmax(scale,fabs((double)diag));
          normal[a][d]=face.n[d];
        }
        wallScale[a]=(float)scale;
        if(!isfinite((double)wallScale[a]))return false;
      }
    }
    // B is geometrical, and is already assembled. No new divergence matrix.
    // Reject a nonzero B coefficient outside the tetrahedron's local star,
    // preserving the original dense patch builder's locality validation.
    for(auto q=bRow[c];q<bRow[c+1];++q){
      int a=0;for(;a<8;++a)if(g[a]==bCol[q])break;
      if(a==8){
        if(bx[q]!=Real(0)||by[q]!=Real(0)||bz[q]!=Real(0))return false;
        continue;
      }
      const float f0=(float)bx[q],f1=(float)by[q],f2=(float)bz[q];
      if(!isfinite((double)f0)||!isfinite((double)f1)||!isfinite((double)f2))return false;
      b[3*a+0]=active[3*a+0]?f0:0.f;
      b[3*a+1]=active[3*a+1]?f1:0.f;
      b[3*a+2]=active[3*a+2]?f2:0.f;
    }
    return true;
  }

  // Computes the same [A24,-B^T;B,0] action as the FP32 dense patch,
  // including FP32 rounding after BF3 rank-one entry completion.
  // Fixed velocity rows are identities, with fixed columns eliminated.
  __device__ bool apply(const float* x,float* y)const {
    for(int a=0;a<8;++a){
      for(int d=0;d<3;++d){
        const int i=3*a+d;
        if(!active[i]){y[i]=x[i];continue;}
        float sum=0.f;
        for(int t=0;t<8;++t){
          const int z=slots[(std::size_t)c*64u+a*8+t];
          if(z<0||(std::size_t)z>=nnz)return false;
          for(int e=0;e<3;++e){
            const int j=3*t+e;
            if(!active[j])continue;
            float aij=(float)coeff(d,e,(std::size_t)z);
            if(a==t && wallScale[a]!=0.f)
              aij=(float)((double)aij+(double)wallScale[a]*
                          (double)normal[a][d]*(double)normal[a][e]);
            if(!isfinite((double)aij))return false;
            sum+=aij*x[j];
          }
        }
        if(c!=pin)sum-=b[i]*x[V];
        if(!isfinite(sum))return false;
        y[i]=sum;
      }
    }
    if(c==pin)y[V]=x[V];
    else {
      float s=0.f;
      for(int i=0;i<V;++i)s+=b[i]*x[i];
      if(!isfinite(s))return false;
      y[V]=s;
    }
    return true;
  }
};

// Two explicitly instantiated small Krylov workspaces, NOT the old 26x25
// basis and 26x25 Hessenberg. The variable total iteration count is restricted
// to 2 or 5 at the native interface. Restart can be 2 or 5, independently.
template<int W>
__device__ inline bool matfree_local_gmres(const MFVankaPatchFP32&patch,
    const float*rhs,int iterations,int restart,float*out){
  float basis[W+1][FV]{};
  double hh[W+1][W]{},cs[W]{},sn[W]{},g[W+1]{};
  double initial=0.0;
  for(int i=0;i<FV;++i){out[i]=0.f;initial+=(double)rhs[i]*(double)rhs[i];}
  initial=sqrt(initial);
  if(!isfinite(initial))return false;
  if(initial<1.e-30)return true;
  int executed=0;
  while(executed<iterations){
    float r[FV]{};
    double nr=0.0;
    if(!executed){
      // x0=0: avoid an otherwise redundant matrix-vector product.
      for(int i=0;i<FV;++i){r[i]=rhs[i];nr+=(double)r[i]*(double)r[i];}
    }else{
      float ax[FV]{};
      if(!patch.apply(out,ax))return false;
      for(int i=0;i<FV;++i){const double a=(double)rhs[i]-(double)ax[i];
        if(!isfinite(a))return false;
        r[i]=(float)a;nr+=a*a;}
    }
    nr=sqrt(nr);
    if(!isfinite(nr))return false;
    if(nr<=1.e-13*initial||nr<1.e-30)return true;
    for(int i=0;i<FV;++i)basis[0][i]=(float)((double)r[i]/nr);
    for(int j=0;j<=W;++j)g[j]=0.0;
    g[0]=nr;
    int steps=0;
    const int remaining=iterations-executed;
    const int limit=(remaining<restart)?remaining:restart;
    for(int j=0;j<limit;++j){
      for(int i=0;i<=j+1;++i)hh[i][j]=0.0;
      float w[FV]{};
      if(!patch.apply(basis[j],w))return false;
      for(int rep=0;rep<2;++rep)for(int i=0;i<=j;++i){
        double dot=0.0;
        for(int t=0;t<FV;++t)dot+=(double)basis[i][t]*(double)w[t];
        hh[i][j]+=dot;
        for(int t=0;t<FV;++t)w[t]-=(float)(dot*basis[i][t]);
      }
      double wn=0.0;
      for(int i=0;i<FV;++i)wn+=(double)w[i]*(double)w[i];
      wn=sqrt(wn);if(!isfinite(wn))return false;
      hh[j+1][j]=wn;
      if(wn>1.e-30)for(int i=0;i<FV;++i)basis[j+1][i]=(float)((double)w[i]/wn);
      for(int i=0;i<j;++i){const double a=hh[i][j],b=hh[i+1][j];
        hh[i][j]=cs[i]*a+sn[i]*b;hh[i+1][j]=-sn[i]*a+cs[i]*b;}
      const double aa=hh[j][j],bb=hh[j+1][j],rho=hypot(aa,bb);
      cs[j]=rho>0?aa/rho:1.0;sn[j]=rho>0?bb/rho:0.0;
      hh[j][j]=rho;hh[j+1][j]=0.0;
      g[j+1]=-sn[j]*g[j];g[j]=cs[j]*g[j];
      ++executed;steps=j+1;
      if(wn<1.e-30||fabs(g[j+1])<=1.e-13*nr)break;
    }
    if(!steps)return false;
    double y[W]{};
    for(int i=steps-1;i>=0;--i){
      double v=g[i];for(int j=i+1;j<steps;++j)v-=hh[i][j]*y[j];
      if(!isfinite(v)||fabs(hh[i][i])<1.e-30)return false;
      y[i]=v/hh[i][i];
    }
    for(int j=0;j<steps;++j)for(int i=0;i<FV;++i)
      out[i]+=(float)(y[j]*basis[j][i]);
    for(int i=0;i<FV;++i)if(!isfinite((double)out[i]))return false;
  }
  return true;
}

__global__ void patch_apply_matrixfree_fp32(int ntet,int nv,int pin,std::size_t nnz,
    const nodals_hxt1::TetVel*tv,const std::int32_t*tetSlot,const Real*k,
    const std::int64_t*brow,const std::int32_t*bcol,
    const Real*bx,const Real*by,const Real*bz,
    const unsigned char*maskXY,const unsigned char*maskZ,
    const int*faceByBubble,const hxt5b::TetFacePlan*faces,
    int iterations,int restart,const Real*r,Real*delta,unsigned long long*bad,
    const Real* x0,const Real* x1,const Real* x2,
    const int* index,const Real* correction,std::size_t ncor,const int*ids,double damping){
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=ntet)return;
  const int c=ids?ids[t]:t;
  MFVankaPatchFP32 p;
  if(!p.initialize(c,nv,pin,nnz,tv,tetSlot,k,brow,bcol,bx,by,bz,
                   maskXY,maskZ,faceByBubble,faces,x0,x1,x2,index,correction,ncor)){
    atomicAdd(bad,1ULL);return;
  }
  float rhs[FV]{},solution[FV]{};
  for(int a=0;a<8;++a)for(int d=0;d<3;++d){
    const int i=3*a+d;
    rhs[i]=p.active[i]?(float)r[(std::size_t)d*nv+p.g[a]]:0.f;
  }
  rhs[V]=(c==pin)?0.f:(float)r[3*(std::size_t)nv+c];
  const bool ok=(restart==2)?matfree_local_gmres<2>(p,rhs,iterations,restart,solution):
                    matfree_local_gmres<5>(p,rhs,iterations,restart,solution);
  if(!ok){atomicAdd(bad,1ULL);return;}
  if(ids){
    // NODALS_VANKA_COLOR_V1: disjoint patch supports, direct update.
    for(int a=0;a<8;++a)for(int d=0;d<3;++d)
      delta[(std::size_t)d*nv+p.g[a]]+=(Real)(damping*(double)solution[3*a+d]);
    if(c!=pin)delta[3*(std::size_t)nv+c]+=(Real)(damping*(double)solution[V]);
  }else{
  for(int a=0;a<8;++a)for(int d=0;d<3;++d)
    atomicAdd(delta+(std::size_t)d*nv+p.g[a],(Real)solution[3*a+d]);
  if(c!=pin)delta[3*(std::size_t)nv+c]=(Real)solution[V];
  }
}
