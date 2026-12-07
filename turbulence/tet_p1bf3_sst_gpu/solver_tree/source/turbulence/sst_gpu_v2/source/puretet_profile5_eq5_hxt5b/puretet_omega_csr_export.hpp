#pragma once
// OMEGA_CSR_SINGLE_STEP_V1: optional dump of the assembled relaxed omega operator.
// Included inside namespace hxt5d after State; no changes to production assembly/solve.
// Standard headers are included outside namespace hxt5d in hxt5d_sst_g2.cuh.
namespace puretet_omega_csr_export {
inline void write_bytes(std::ofstream &out,const void *data,std::size_t bytes){
  if(bytes)out.write(reinterpret_cast<const char*>(data),static_cast<std::streamsize>(bytes));
  if(!out)throw std::runtime_error("OMEGA_CSR_DUMP write failure");
}
template<class T> inline void write_arr(std::ofstream&out,const std::vector<T>&v){
  write_bytes(out,v.data(),v.size()*sizeof(T));
}
inline void maybe_dump(int it,const hxt4b::GpuCSR&A,const State&S,
                       const Dev<Real>&vol,const Dev<Real>&inlet,const Dev<Real>&wall){
  const char* ip=std::getenv("PURETET_OMEGA_CSR_DUMP_IT");
  const char* path=std::getenv("PURETET_OMEGA_CSR_DUMP_PATH");
  if(!ip||!*ip||!path||!*path)return;
  const int wanted=std::stoi(ip);
  if(it!=wanted)return;
  const int nv=S.nvert,n=A.n;
  if(!(nv>0&&nv<=n))throw std::runtime_error("OMEGA_CSR_DUMP invalid nvert");
  const auto fullRow=puretet_omega_diag::download(A.row,(size_t)n+1);
  const auto fullCol=puretet_omega_diag::download(A.col,A.nnz);
  const auto aval=puretet_omega_diag::download(A.val,A.nnz);
  const auto abase=puretet_omega_diag::download(A.base,A.nnz);
  const auto aconv=puretet_omega_diag::download(A.conv,A.nnz);
  const auto avol=puretet_omega_diag::download(vol,A.nnz);
  const auto ain=puretet_omega_diag::download(inlet,A.nnz);
  const auto awall=puretet_omega_diag::download(wall,A.nnz);
  const auto omega=puretet_omega_diag::download(S.omega,(size_t)n);
  const auto old=puretet_omega_diag::download(S.oldW,(size_t)n);
  const auto rhs=puretet_omega_diag::download(S.rhs,(size_t)n);
  const auto fixed=puretet_omega_diag::download(S.strongOmegaFixed,(size_t)n);
  const bool haveReaction=(hxt5c::puretet_source_exp1::lastOuter==it &&
                           hxt5c::puretet_source_exp1::lastReaction.size()==A.nnz);
  const auto&react=hxt5c::puretet_source_exp1::lastReaction;
  std::vector<std::int64_t> rows((size_t)nv+1,0);
  std::vector<std::int32_t> cols;
  std::vector<double> v,base,conv,volume,inf,wallf,reaction;
  std::vector<double> rhsVertex((size_t)nv),raw((size_t)nv),previous((size_t)nv),outside((size_t)nv,0);
  std::vector<std::uint8_t> mask((size_t)nv);
  cols.reserve(A.nnz/5);v.reserve(A.nnz/5);
  std::int64_t outOfVertexEntries=0;
  for(int i=0;i<nv;++i){
    rhsVertex[(size_t)i]=(double)rhs[(size_t)i];
    raw[(size_t)i]=(double)omega[(size_t)i];
    previous[(size_t)i]=(double)old[(size_t)i];
    mask[(size_t)i]=(std::uint8_t)fixed[(size_t)i];
    for(std::int64_t p=fullRow[(size_t)i];p<fullRow[(size_t)i+1];++p){
      const std::size_t q=(std::size_t)p;
      const int j=fullCol[q];
      if(j<0||j>=n)throw std::runtime_error("OMEGA_CSR_DUMP invalid col");
      if(j>=nv){outside[(size_t)i]+=(double)aval[q]*(double)omega[(size_t)j];++outOfVertexEntries;continue;}
      cols.push_back((std::int32_t)j);
      v.push_back((double)aval[q]);base.push_back((double)abase[q]);
      conv.push_back((double)aconv[q]);volume.push_back((double)avol[q]);
      inf.push_back((double)ain[q]);wallf.push_back((double)awall[q]);
      reaction.push_back(haveReaction?(double)react[q]:0.0);
    }
    rows[(size_t)i+1]=(std::int64_t)cols.size();
  }
  std::ofstream out(path,std::ios::binary|std::ios::trunc);
  if(!out)throw std::runtime_error(std::string("OMEGA_CSR_DUMP cannot open ")+path);
  const char magic[16]="OMEGA_AUDIT_V1";
  const std::int64_t dims[4]={(std::int64_t)it,(std::int64_t)nv,(std::int64_t)cols.size(),(std::int64_t)n};
  const std::int64_t flags[2]={haveReaction?1:0,outOfVertexEntries};
  write_bytes(out,magic,sizeof(magic));write_bytes(out,dims,sizeof(dims));write_bytes(out,flags,sizeof(flags));
  write_arr(out,rows);write_arr(out,cols);
  write_arr(out,v);write_arr(out,base);write_arr(out,conv);write_arr(out,volume);
  write_arr(out,inf);write_arr(out,wallf);write_arr(out,reaction);
  write_arr(out,rhsVertex);write_arr(out,raw);write_arr(out,previous);write_arr(out,outside);write_arr(out,mask);
  out.close();if(!out)throw std::runtime_error("OMEGA_CSR_DUMP close failure");
  int nFixed=0,nRawNeg=0;for(int i=0;i<nv;++i){nFixed+=(mask[(size_t)i]!=0);nRawNeg+=(raw[(size_t)i]<0);}
  std::printf("OMEGA_CSR_DUMP it=%d nVertex=%d fullDofs=%d vertexNnz=%zu fixed=%d rawNegative=%d outsideVertexEntries=%lld reactionSplit=%d file=%s status=PASS\n",
    it,nv,n,cols.size(),nFixed,nRawNeg,(long long)outOfVertexEntries,(int)haveReaction,path);
  std::fflush(stdout);
}
} // namespace puretet_omega_csr_export
