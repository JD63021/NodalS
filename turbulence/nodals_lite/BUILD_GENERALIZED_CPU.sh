#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
base=build/generalized_cpu
mkdir -p "$base" generalized_cpu/build
cxx=${CXX:-g++}
flags=(-std=c++17 -O3 -shared -fPIC -fopenmp)
opts=(-DNODALS_CPU_OMP_FLOW -DNODALS_CPU_OMP_LINEAR -DNODALS_CPU_OMP_SCALAR)
flow=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT -DNODALS_CPU_ADAPTIVE)
"$cxx" "${flags[@]}" src/wall_distance.cpp -o "$base/libdistance.so"
"$cxx" "${flags[@]}" src/host_csr.cpp -o "$base/libhostcsr.so"
"$cxx" "${flags[@]}" "${opts[@]}" src/simple_native.cpp tests/cpu_omp_m2_probe.cpp -o "$base/libsimple_cpu.so"
"$cxx" "${flags[@]}" "${opts[@]}" "${flow[@]}" src/rans_native.cpp -o "$base/librans_full32_wall_split_cpu.so"
for n in a4 a7; do
    "$cxx" "${flags[@]}" "generalized_cpu/${n}_adaptive_sampler.cpp" -o "generalized_cpu/build/lib${n}_adaptive_sampler.so"
done
printf 'Built isolated generalized CPU libraries: %s\n' "$base"
