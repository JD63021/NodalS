#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"/..
mkdir -p build/cpu_mpi
flags=(-std=c++17 -O3 -DNDEBUG -ffp-contract=off)
if [[ ${NATIVE:-0} == 1 ]]; then flags+=(-march=native); fi
flow=(-DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT)
if [[ ${SIMD:-1} == 0 ]]; then flow+=(-DNODALS_MPI_NO_AVX2); fi
"${CXX:-g++}" "${flags[@]}" -fopenmp -fPIC -shared src/wall_distance.cpp -o build/cpu_mpi/libdistance.so
"${MPICXX:-mpicxx}" "${flags[@]}" "${flow[@]}" mpi/main.cpp -o build/cpu_mpi/nodals_mpi
"${MPICXX:-mpicxx}" "${flags[@]}" mpi/test_amg.cpp -o build/cpu_mpi/test_amg
if [[ ${TEST_SWEEPS:-0} == 1 ]]; then
    "${MPICXX:-mpicxx}" "${flags[@]}" -O1 "${flow[@]}" mpi/test_sweeps.cpp -o build/cpu_mpi/test_sweeps
fi
echo "Built build/cpu_mpi/nodals_mpi"
