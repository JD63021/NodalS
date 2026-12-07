#pragma once
// NODALS_OMEGA_CONV_GRAPH_V1
// Included INSIDE namespace hxt5c; Real and GPU CSR are already defined.
// The correction is NOT an AFC/MCL scheme. It is a componentwise,
// row-sum-preserving graph-viscosity test identical to the SciPy
// 'convection_only' correction for the active P1 vertex block.
// C is the frozen scalar convection matrix. Do not mutate C:
// it is shared with the k equation and may be reused elsewhere.
__global__ void omega_conv_graph_q1_kernel(
    int nv,
    const std::int64_t* row,
    const std::int32_t* col,
    const std::int32_t* diagPos,
    const Real* conv,
    Real* val,
    unsigned long long* stats)
{
  const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);
  if(i>=nv)return;
  const std::int64_t rb=row[i],re=row[i+1];
  const std::int32_t dp=diagPos[i];
  if(dp<rb || dp>=re || col[dp]!=i){atomicAdd(stats+1,1ULL);return;}
  Real rowAdded=Real(0);
  unsigned long long count=0;
  for(std::int64_t q=rb;q<re;++q){
    const int j=col[q];
    if(j==i || j>=nv)continue; // masked BF3 enrichment: unchanged
    const Real cij=conv[q];
    if(!isfinite((double)cij)){atomicAdd(stats+1,1ULL);continue;}
    if(cij>Real(0)){
      val[q]-=cij;
      rowAdded+=cij;
      ++count;
    }
  }
  val[dp]+=rowAdded; // sum_j D_ij = 0, so constant-state consistency
  if(count)atomicAdd(stats,count);
}
