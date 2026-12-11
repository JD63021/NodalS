#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p build/cpu_omp_m1
flags=(-std=c++17 -O3 -shared -fPIC -DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT)
cxx=${CXX:-g++}
# Deliberately use separate filenames: never replace an existing CPU or CUDA library.
"$cxx" "${flags[@]}" src/rans_native.cpp -o build/cpu_omp_m1/librans_serial.so
"$cxx" "${flags[@]}" -fopenmp -DNODALS_CPU_OMP_FLOW src/rans_native.cpp tests/cpu_omp_m1_probe.cpp -o build/cpu_omp_m1/librans_omp.so
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_DYNAMIC=false
export OMP_PLACES=${OMP_PLACES:-cores} OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_SCHEDULE=${OMP_SCHEDULE:-static}
python tests/audit_cpu_omp_m1.py "$@"
