#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p build
"${CXX:-g++}" -O3 -std=c++17 -fopenmp -fPIC -shared -I. momentum_bench.cpp -o build/libmom_cpu.so
if [[ ${1:-gpu} == gpu ]]; then
 "${NVCC:-nvcc}" -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_86}" -x cu -I. -shared -Xcompiler=-fPIC momentum_bench.cpp -o build/libmom_gpu.so
fi
