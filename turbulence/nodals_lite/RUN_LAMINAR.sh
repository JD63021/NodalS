#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
casefile=${1:-cases/laminar_pipe50.case}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
backend=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["backend"])' "$casefile")
# Reuse published-ABI libraries only; isolated wall_sst/build is incompatible.
mkdir -p build
flags=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32)
if [[ ! -f build/libhostcsr.so ]]; then
  ${CXX:-g++} -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC src/host_csr.cpp -o build/libhostcsr.so
fi
if [[ $backend == gpu ]]; then
  opts=(-std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC)
  if [[ ! -f build/libsimple.so ]]; then
    bash IMPORT_NODALS_AMG.sh
    ${NVCC:-nvcc} "${opts[@]}" -Xcompiler=-pthread -DSMP_PMIS src/simple_native.cpp -o build/libsimple.so
  fi
  if [[ ! -f build/librans_full32.so ]]; then
    ${NVCC:-nvcc} "${opts[@]}" "${flags[@]}" src/rans_native.cpp -o build/librans_full32.so
  fi
elif [[ $backend == cpu ]]; then
  if [[ ! -f build/libsimple_cpu.so ]]; then ${CXX:-g++} -std=c++17 -O3 -shared -fPIC src/simple_native.cpp -o build/libsimple_cpu.so; fi
  if [[ ! -f build/librans_full32_cpu.so ]]; then ${CXX:-g++} -std=c++17 -O3 -shared -fPIC "${flags[@]}" src/rans_native.cpp -o build/librans_full32_cpu.so; fi
else echo 'backend must be gpu or cpu' >&2;exit 2;fi
exec python -u run_general.py "$casefile"
