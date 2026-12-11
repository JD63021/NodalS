#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
base=build/cpu_omp_m3
mkdir -p "$base"/{serial,omp}
cxx=${CXX:-g++}
flags=(-std=c++17 -O3 -shared -fPIC)
flow=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT)
# Only the isolated experimental directory is written; no nvcc or GPU binaries.
"$cxx" "${flags[@]}" -fopenmp src/wall_distance.cpp -o "$base/libdistance.so"
"$cxx" "${flags[@]}" -fopenmp src/host_csr.cpp -o "$base/libhostcsr.so"
for mode in serial omp; do
  opts=()
  if [[ $mode == omp ]]; then opts=(-fopenmp -DNODALS_CPU_OMP_FLOW -DNODALS_CPU_OMP_LINEAR -DNODALS_CPU_OMP_SCALAR); fi
  probe=(); if [[ $mode == omp ]]; then probe=(tests/cpu_omp_m2_probe.cpp); fi
  "$cxx" "${flags[@]}" "${opts[@]}" src/simple_native.cpp "${probe[@]}" -o "$base/$mode/libsimple_cpu.so"
  "$cxx" "${flags[@]}" "${flow[@]}" "${opts[@]}" src/rans_native.cpp -o "$base/$mode/librans_full32_wall_split_cpu.so"
  ln -sfn ../libdistance.so "$base/$mode/libdistance.so"
  ln -sfn ../libhostcsr.so "$base/$mode/libhostcsr.so"
done
printf 'M3 CPU libraries built in %s\n' "$base"
python PREPARE_CPU_OMP_M3.py
