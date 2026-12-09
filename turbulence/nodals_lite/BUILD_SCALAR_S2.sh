#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p build
mode=${1:-gpu}
common=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32)
for arm in full32 full32_direct; do
 flags=("${common[@]}")
 [[ $arm != full32_direct ]] || flags+=(-DNODALS_SCALAR_DIRECT)
 ${CXX:-g++} -std=c++17 -O3 -shared -fPIC "${flags[@]}" src/rans_native.cpp -o "build/librans_${arm}_cpu.so"
done
${CXX:-g++} -std=c++17 -O3 -fopenmp -shared -fPIC src/wall_distance.cpp -o build/libdistance.so
${CXX:-g++} -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC src/host_csr.cpp -o build/libhostcsr.so
${CXX:-g++} -std=c++17 -O3 -shared -fPIC src/simple_native.cpp -o build/libsimple_cpu.so
if [[ $mode == gpu ]]; then
 bash IMPORT_NODALS_AMG.sh
 opts=(-std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC)
 ${NVCC:-nvcc} "${opts[@]}" -Xcompiler=-pthread -DSMP_PMIS src/simple_native.cpp -o build/libsimple.so
 for arm in full32 full32_direct; do
  flags=("${common[@]}")
  [[ $arm != full32_direct ]] || flags+=(-DNODALS_SCALAR_DIRECT)
  ${NVCC:-nvcc} "${opts[@]}" -Xptxas=-v "${flags[@]}" src/rans_native.cpp -o "build/librans_$arm.so"
 done
elif [[ $mode == cpu ]]; then
 cp build/libsimple_cpu.so build/libsimple.so
 for arm in full32 full32_direct; do cp "build/librans_${arm}_cpu.so" "build/librans_$arm.so"; done
else exit 2; fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/audit_scalar_s2.py "$mode"
