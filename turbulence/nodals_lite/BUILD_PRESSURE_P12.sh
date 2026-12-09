#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-gpu}
# Reuse the already validated native wall-profile binaries if explicitly supplied.
if [[ $# -ge 2 ]]; then
  src=$(realpath "$2")
  mkdir -p build
  for lib in libdistance.so libsimple.so libsimple_cpu.so librans_full32_wall_split.so librans_full32_wall_split_cpu.so; do
    test -f "$src/build/$lib"
    cp "$src/build/$lib" "build/$lib"
  done
  ${CXX:-g++} -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC src/host_csr.cpp -o build/libhostcsr.so
else
  bash BUILD_WALL_PROFILE.sh "$mode"
fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/audit_pressure_cache.py
