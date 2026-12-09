#pragma once
// Included only by the GPU SIMPLE translation unit. Upstream algorithms unchanged.
#include <cuda_runtime.h>
#include <stdexcept>
inline void pmis_cuda_check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
#define HXT1_CUDA(x) pmis_cuda_check(x)
#include "../vendor/nodals_amg/hybrid_amg.cuh"
#undef HXT1_CUDA
