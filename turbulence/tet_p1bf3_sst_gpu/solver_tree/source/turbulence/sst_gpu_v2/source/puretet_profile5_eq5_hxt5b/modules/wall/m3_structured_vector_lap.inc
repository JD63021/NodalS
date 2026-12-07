// STAGE_B_STRUCTURED_M3_VECTOR_LAPLACIAN_20261116
// Exact FP64 operator K=T^T(diag(Ax,Ay,Az)+W)T.
// Three already-assembled momentum CSR value arrays remain the base.
// Only entries touched by F1B / BF3 projection occupy additional storage.
// The shared CSR topology is UNCHANGED. No new element-volume integration.
// Included inside namespace hxt5d.
struct M3StructuredVector {
  Dev<int> lookup; // global CSR slot -> compact correction entry, -1 outside boundary closure
  Dev<Real> delta; // nine component blocks over compact correction entries
  std::size_t active=0,nnz=0;
  void initialize(const hxt4b::CSRHost&host,const nodals_hxt1::HostMesh&mesh,
                  const std::vector<hxt5b::TetFacePlan>&faces){
    nnz=host.col.size();
    std::vector<unsigned char> mark(nnz,0);
    auto markSlot=[&](int i,int j){
      if(i<0||i>=host.n||j<0||j>=host.n)
        throw std::runtime_error("structured M3 invalid vertex/bubble index");
      const auto start=host.row[(std::size_t)i],end=host.row[(std::size_t)i+1];
      const auto it=std::lower_bound(host.col.begin()+start,host.col.begin()+end,j);
      if(it==host.col.begin()+end || *it!=j)
        throw std::runtime_error("structured M3 missing CSR closure entry");
      mark[(std::size_t)(it-host.col.begin())]=1;
    };
    for(const auto&face:faces){
      if((std::size_t)face.cell>=mesh.tetVel.size() || (int)face.lf<0 || (int)face.lf>3)
        throw std::runtime_error("structured M3 invalid wall face");
      const auto&t=mesh.tetVel[(std::size_t)face.cell];
      const int bubble=t.g[4+(int)face.lf];
      const int vv[3]={t.g[hxt2::c_tet_face[(int)face.lf][0]],
                       t.g[hxt2::c_tet_face[(int)face.lf][1]],
                       t.g[hxt2::c_tet_face[(int)face.lf][2]]};
      // W is accumulated on the 8x8 element closure, even for zero entries.
      for(int a=0;a<8;++a)for(int b=0;b<8;++b)
        mark[(std::size_t)host.tetSlot[(std::size_t)face.cell*64+a*8+b]]=1;
      // Right transform: source i,bubble; targets i,bubble and i,face vertices.
      // Left transform: source bubble,j; targets bubble,j and face vertex,j.
      for(auto q=host.row[(std::size_t)bubble];q<host.row[(std::size_t)bubble+1];++q){
        const int other=host.col[(std::size_t)q];
        markSlot(other,bubble);markSlot(bubble,other);
        for(int a=0;a<3;++a){markSlot(other,vv[a]);markSlot(vv[a],other);}
      }
    }
    std::vector<int> hlookup(nnz,-1);
    for(std::size_t q=0;q<nnz;++q)if(mark[q]){
      if(active >= (std::size_t)std::numeric_limits<int>::max())
        throw std::runtime_error("structured M3 correction indices exceed INT_MAX");
      hlookup[q]=(int)active++;
    }
    lookup.upload(hlookup);
    if(active==0)throw std::runtime_error("structured M3 requires wall faces");
    delta.allocate_zeros(9ull*active);
    stage6_mem::tag(lookup.p,"momentum/m3_structured_slot_map");
    stage6_mem::tag(delta.p,"momentum/m3_structured_corrections");
    std::printf("NODALS_M3_STRUCTURED_STORAGE csrNnz=%zu activeNnz=%zu fraction=%.8f "
      "correctionMiB=%.3f mapMiB=%.3f retainedM3MiB=0 status=EXPERIMENTAL\n",
      nnz,active,(double)active/(double)nnz,
      (double)(9ull*active*sizeof(Real))/1048576.,
      (double)(nnz*sizeof(int))/1048576.);
  }
};
__device__ __forceinline__ Real m3_struct_fetch(int d,int e,std::size_t q,
    const Real*ax,const Real*ay,const Real*az,const int*map,
    const Real*delta,std::size_t nActive){
  Real b=(d==e ? (d==0?ax[q]:(d==1?ay[q]:az[q])) : Real(0));
  const int p=map[q];
  if(p>=0)b+=delta[((std::size_t)d*3+e)*nActive+(std::size_t)p];
  return b;
}
__global__ void m3_struct_f1b(int nf,const hxt5b::TetFacePlan*faces,
    const std::int32_t*tetSlot,const double*faceC,const int*map,
    std::size_t active,Real*delta,unsigned long long*bad){
  const int fi=(int)blockIdx.x,k=(int)threadIdx.x;
  if(fi>=nf||k>=64)return;
  const auto&f=faces[fi];
  const int p=map[tetSlot[(std::size_t)f.cell*64+(std::size_t)k]];
  if(p<0){atomicAdd(bad,1ULL);return;}
  const double v=faceC[(std::size_t)fi*64+(std::size_t)k];
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)if(i!=j)
    atomicAdd(delta+((std::size_t)i*3+j)*active+(std::size_t)p,
      (Real)(f.n[i]*f.n[j]*v));
}
// In-place right transform. The bubble source column is disjoint from all
// other face columns. As with validated Stage A, vertex scatter uses atomics.
__global__ void m3_struct_right(int nf,const hxt5b::TetFacePlan*faces,
    const nodals_hxt1::TetVel*tv,const std::int64_t*row,
    const std::int32_t*col,const Real*ax,const Real*ay,const Real*az,
    const int*map,std::size_t active,Real*delta,unsigned long long*bad){
  const int fi=(int)blockIdx.x;if(fi>=nf)return;
  const auto f=faces[fi];const auto t=tv[f.cell];
  const int bubble=t.g[4+(int)f.lf];
  const double n[3]={f.n[0],f.n[1],f.n[2]};
  const int vert[3]={t.g[hxt2::c_tet_face[(int)f.lf][0]],
      t.g[hxt2::c_tet_face[(int)f.lf][1]],
      t.g[hxt2::c_tet_face[(int)f.lf][2]]};
  for(auto q=row[bubble]+threadIdx.x;q<row[bubble+1];q+=blockDim.x){
    const int i=col[q],source=m3_lookup(row,col,i,bubble);
    if(source<0){atomicAdd(bad,1ULL);continue;}
    const int ps=map[(std::size_t)source];
    if(ps<0){atomicAdd(bad,1ULL);continue;}
    int dst[3];for(int a=0;a<3;++a){
      const int loc=m3_lookup(row,col,i,vert[a]);
      dst[a]=loc<0?-1:map[(std::size_t)loc];}
    for(int r=0;r<3;++r){
      double mn=0.;for(int c=0;c<3;++c)mn+=(double)m3_struct_fetch(r,c,
        (std::size_t)source,ax,ay,az,map,delta,active)*n[c];
      for(int c=0;c<3;++c){
        const Real step=(Real)(-mn*n[c]);
        atomicAdd(delta+((std::size_t)r*3+c)*active+(std::size_t)ps,step);
        for(int a=0;a<3;++a){if(dst[a]<0){atomicAdd(bad,1ULL);continue;}
          atomicAdd(delta+((std::size_t)r*3+c)*active+(std::size_t)dst[a],
            (Real)((20./27.)*(double)step));}
      }
    }
  }
}
__global__ void m3_struct_left(int nf,const hxt5b::TetFacePlan*faces,
    const nodals_hxt1::TetVel*tv,const std::int64_t*row,
    const std::int32_t*col,const Real*ax,const Real*ay,const Real*az,
    const int*map,std::size_t active,Real*delta,unsigned long long*bad){
  const int fi=(int)blockIdx.x;if(fi>=nf)return;
  const auto f=faces[fi];const auto t=tv[f.cell];
  const int bubble=t.g[4+(int)f.lf];
  const double n[3]={f.n[0],f.n[1],f.n[2]};
  const int vert[3]={t.g[hxt2::c_tet_face[(int)f.lf][0]],
      t.g[hxt2::c_tet_face[(int)f.lf][1]],
      t.g[hxt2::c_tet_face[(int)f.lf][2]]};
  for(auto q=row[bubble]+threadIdx.x;q<row[bubble+1];q+=blockDim.x){
    const int j=col[q],ps=map[(std::size_t)q];
    if(ps<0){atomicAdd(bad,1ULL);continue;}
    int dst[3];for(int a=0;a<3;++a){
      const int loc=m3_lookup(row,col,vert[a],j);
      dst[a]=loc<0?-1:map[(std::size_t)loc];}
    for(int c=0;c<3;++c){
      double nm=0.;for(int r=0;r<3;++r)nm+=n[r]*(double)m3_struct_fetch(r,c,
        (std::size_t)q,ax,ay,az,map,delta,active);
      for(int r=0;r<3;++r){
        const Real step=(Real)(-n[r]*nm);
        atomicAdd(delta+((std::size_t)r*3+c)*active+(std::size_t)ps,step);
        for(int a=0;a<3;++a){if(dst[a]<0){atomicAdd(bad,1ULL);continue;}
          atomicAdd(delta+((std::size_t)r*3+c)*active+(std::size_t)dst[a],
            (Real)((20./27.)*(double)step));}
      }
    }
  }
}
inline void m3_struct_build(const S22D4DOperator&op,M3StructuredVector&v,
    unsigned long long*bad){
  if(op.implicitDev||op.emacPicard||!op.f1bFaceCoupling||!op.bf3FluxMode)
    throw std::runtime_error("structured M3 requires vector Laplacian, advective, F1B and BF3");
  HXT1_CUDA(cudaMemset(v.delta.p,0,v.delta.n*sizeof(Real)));
  HXT1_CUDA(cudaMemset(bad,0,sizeof(unsigned long long)));
  m3_struct_f1b<<<op.nfaces,64>>>(op.nfaces,op.faces,op.A.tetSlot.p,
    op.f1bFaceCoupling,v.lookup.p,v.active,v.delta.p,bad);
  m3_struct_right<<<op.nfaces,128>>>(op.nfaces,op.faces,op.tvel,
    op.A.row.p,op.A.col.p,op.v0,op.v1,op.v2,
    v.lookup.p,v.active,v.delta.p,bad);
  m3_struct_left<<<op.nfaces,128>>>(op.nfaces,op.faces,op.tvel,
    op.A.row.p,op.A.col.p,op.v0,op.v1,op.v2,
    v.lookup.p,v.active,v.delta.p,bad);
  HXT1_CUDA(cudaGetLastError());HXT1_CUDA(cudaDeviceSynchronize());
  unsigned long long errors=0;
  HXT1_CUDA(cudaMemcpy(&errors,bad,sizeof(errors),cudaMemcpyDeviceToHost));
  if(errors)throw std::runtime_error("structured M3 CSR closure/assembly errors="+std::to_string(errors));
}
__global__ void m3_struct_spmv(int nv,std::size_t nnz,
    const std::int64_t*row,const std::int32_t*col,
    const Real*ax,const Real*ay,const Real*az,
    const int*map,const Real*delta,std::size_t active,
    const Real*x,Real*y,const unsigned char*maskXY,const unsigned char*maskZ){
  const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(i>=nv)return;
  double sum[3]={0.,0.,0.};
  for(auto q=row[i];q<row[i+1];++q){
    const int j=col[q];const double xx[3]={(double)x[j],
      (double)x[(std::size_t)nv+j],(double)x[2*(std::size_t)nv+j]};
    sum[0]+=(double)ax[q]*xx[0];sum[1]+=(double)ay[q]*xx[1];sum[2]+=(double)az[q]*xx[2];
    const int p=map[q];
    if(p>=0)for(int d=0;d<3;++d)for(int e=0;e<3;++e)
      sum[d]+=(double)delta[((std::size_t)d*3+e)*active+(std::size_t)p]*xx[e];
  }
  for(int d=0;d<3;++d)y[(std::size_t)d*nv+i]=
    (d==2?maskZ[i]:maskXY[i])?Real(0):(Real)sum[d];
}
__global__ void m3_struct_compare(int nv,std::size_t nnz,
    const Real*k,const Real*ax,const Real*ay,const Real*az,
    const int*map,const Real*delta,std::size_t active,double*stats){
  __shared__ double err[256],ref[256],bad[256];
  const int lane=threadIdx.x;
  double e=0.,r=0.,b=0.;
  const std::size_t total=9ull*nnz;
  for(std::size_t id=(std::size_t)blockIdx.x*blockDim.x+lane;
      id<total;id+=(std::size_t)blockDim.x*gridDim.x){
    const int component=(int)(id/nnz),d=component/3,c=component%3;
    const std::size_t q=id%nnz;
    const double a=(double)m3_struct_fetch(d,c,q,ax,ay,az,map,delta,active);
    const double v=(double)k[id];
    if(!isfinite(a)||!isfinite(v)){b+=1.;continue;}
    const double diff=a-v;e+=diff*diff;r+=v*v;
  }
  err[lane]=e;ref[lane]=r;bad[lane]=b;__syncthreads();
  for(int stride=128;stride;stride>>=1){if(lane<stride){err[lane]+=err[lane+stride];
    ref[lane]+=ref[lane+stride];bad[lane]+=bad[lane+stride];}__syncthreads();}
  if(!lane){atomicAdd(stats,err[0]);atomicAdd(stats+1,ref[0]);atomicAdd(stats+2,bad[0]);}
}
