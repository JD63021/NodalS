#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-gpu}
[[ $mode == gpu || $mode == cpu ]] || { echo 'mode must be gpu or cpu' >&2; exit 2; }
if [[ $# -ge 2 ]]; then
 src=$(realpath "$2")
 mkdir -p build
 for lib in libdistance.so libhostcsr.so libsimple_cpu.so; do
  test -f "$src/build/$lib"
  cp "$src/build/$lib" "build/$lib"
 done
 if [[ $mode == gpu ]]; then cp "$src/build/libsimple.so" build/libsimple.so; else cp build/libsimple_cpu.so build/libsimple.so; fi
 flags=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT)
 ${CXX:-g++} -std=c++17 -O3 -shared -fPIC "${flags[@]}" src/rans_native.cpp -o build/librans_full32_wall_split_cpu.so
 if [[ $mode == gpu ]]; then
  ${NVCC:-nvcc} -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC -Xptxas=-v "${flags[@]}" src/rans_native.cpp -o build/librans_full32_wall_split.so
 else cp build/librans_full32_wall_split_cpu.so build/librans_full32_wall_split.so; fi
else
 bash BUILD_PRESSURE_P12.sh "$mode"
fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/audit_scalar_s3.py "$mode"
