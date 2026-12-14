#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p build
CXX=${CXX:-g++}
NVCC=${NVCC:-nvcc}
"$CXX" -std=c++17 -O3 -shared -fPIC a4_scalar_fgs.cpp -o build/liba4_scalar_fgs_cpu.so
OPENBLAS_NUM_THREADS=1 python AUDIT_A4_FGS.py --backend cpu
"$NVCC" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC a4_scalar_fgs.cpp -lcublas -o build/liba4_scalar_fgs_gpu.so
OPENBLAS_NUM_THREADS=1 python AUDIT_A4_FGS.py --backend gpu
