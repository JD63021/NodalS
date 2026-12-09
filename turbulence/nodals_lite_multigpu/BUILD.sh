#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p build
mode=${1:-gpu}
"${CXX:-g++}" -std=c++17 -O3 -fopenmp -shared -fPIC src/wall_distance.cpp -o build/libdistance.so
"${CXX:-g++}" -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC src/host_csr.cpp -o build/libhostcsr.so
if [[ $mode == gpu ]]; then
  bash IMPORT_NODALS_AMG.sh
  "${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu tests/audit.cpp -o build/tet_audit
  "${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC,-pthread -DSMP_PMIS src/simple_native.cpp -o build/libsimple.so
  "${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC src/rans_native.cpp -o build/librans.so
elif [[ $mode == cpu ]]; then
  "${CXX:-g++}" -std=c++17 -O3 tests/audit.cpp -o build/tet_audit
  "${CXX:-g++}" -std=c++17 -O3 -shared -fPIC src/simple_native.cpp -o build/libsimple.so
  "${CXX:-g++}" -std=c++17 -O3 -shared -fPIC src/rans_native.cpp -o build/librans.so
else exit 2; fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_cached_products.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_block_schur.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_m6de.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_m6f.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_m6g1.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_m6g2.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_m6g3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_g4a.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_g4b.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/test_g5a.py
