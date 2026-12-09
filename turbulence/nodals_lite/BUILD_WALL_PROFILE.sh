#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-gpu}
bash BUILD_SCALAR_S2.sh "$mode"
flags=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT)
${CXX:-g++} -std=c++17 -O3 -shared -fPIC "${flags[@]}" src/rans_native.cpp -o build/librans_full32_wall_split_cpu.so
if [[ $mode == gpu ]]; then
 ${NVCC:-nvcc} -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC -Xptxas=-v "${flags[@]}" src/rans_native.cpp -o build/librans_full32_wall_split.so
elif [[ $mode == cpu ]]; then
 cp build/librans_full32_wall_split_cpu.so build/librans_full32_wall_split.so
else exit 2; fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/audit_wall_profile.py cpu
if [[ $mode == gpu ]]; then OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/audit_wall_profile.py gpu; fi
