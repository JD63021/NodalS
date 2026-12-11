#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p build/cpu_omp_m2
cxx=${CXX:-g++}
flags=(-std=c++17 -O3 -shared -fPIC)
flow=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT)
"$cxx" "${flags[@]}" src/simple_native.cpp -o build/cpu_omp_m2/libsimple_serial.so
"$cxx" "${flags[@]}" -fopenmp -DNODALS_CPU_OMP_LINEAR src/simple_native.cpp tests/cpu_omp_m2_probe.cpp -o build/cpu_omp_m2/libsimple_omp.so
"$cxx" "${flags[@]}" "${flow[@]}" -fopenmp -DNODALS_CPU_OMP_FLOW -DNODALS_CPU_OMP_LINEAR src/rans_native.cpp -o build/cpu_omp_m2/librans_omp.so
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_DYNAMIC=false OMP_NUM_THREADS=1
export OMP_PLACES=${OMP_PLACES:-cores} OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_SCHEDULE=${OMP_SCHEDULE:-static}
python tests/audit_cpu_omp_m2.py "$@"
