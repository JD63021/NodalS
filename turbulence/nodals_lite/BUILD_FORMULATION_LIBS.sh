#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-gpu}; shift || true
[[ $mode == gpu || $mode == cpu ]] || { echo 'usage: BUILD_FORMULATION_LIBS.sh [gpu|cpu] [native library variants...]' >&2; exit 2; }
if [[ $# == 0 ]]; then set -- full32_wall_split; fi
mkdir -p build
# The wall quadrature and native ABI changed. SIMPLE, AMG and host CSR are unchanged.
${CXX:-g++} -std=c++17 -O3 -fopenmp -shared -fPIC src/wall_distance.cpp -o build/libdistance.so
for arm in "$@"; do
  flags=(-DNODALS_BF3_LR)
  case "$arm" in
    lowrank) ;;
    analytic) flags+=(-DNODALS_BF3_ANALYTIC);;
    stabilized) flags+=(-DNODALS_BF3_STAB);;
    fp32) flags+=(-DNODALS_BF3_STAB -DNODALS_BF3_FP32);;
    full32|full32_direct|full32_wall_split)
      flags+=(-DNODALS_BF3_STAB -DNODALS_BF3_FULL32)
      [[ $arm == full32 ]] || flags+=(-DNODALS_SCALAR_DIRECT)
      [[ $arm != full32_wall_split ]] || flags+=(-DNODALS_WALL_SPLIT);;
    *) echo "Unknown native library variant: $arm" >&2; exit 2;;
  esac
  echo "BUILD $arm CPU"
  ${CXX:-g++} -std=c++17 -O3 -shared -fPIC "${flags[@]}" src/rans_native.cpp -o "build/librans_${arm}_cpu.so"
  if [[ $mode == gpu ]]; then
    echo "BUILD $arm CUDA ${CUDA_ARCH:-sm_86}"
    ${NVCC:-nvcc} -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC -Xptxas=-v "${flags[@]}" src/rans_native.cpp -o "build/librans_$arm.so"
  fi
done
python tests/audit_formulation_distance.py
# No CPU binary is copied to a GPU filename. No change to existing SIMPLE libraries.
echo 'Formulation libraries built; the selected formulation is now editable in the .case without recompilation.'
