#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p build audit_results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mode="${1:-gpu}"
if [[ "$mode" == gpu ]]; then
  NVCC="${NVCC:-nvcc}"
  "$NVCC" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu tests/audit.cpp -o build/tet_audit
  args=(--gpu)
elif [[ "$mode" == cpu ]]; then
  "${CXX:-g++}" -std=c++17 -O3 tests/audit.cpp -o build/tet_audit
  args=()
else
  echo "Usage: $0 [gpu|cpu]" >&2; exit 2
fi
python tests/compare.py --exe build/tet_audit --out audit_results "${args[@]}" | tee audit_results/pipe.log
python tests/delaunay.py --exe build/tet_audit --out audit_results "${args[@]}" | tee audit_results/delaunay.log
echo "M1/M2 $mode matrix audit PASS"
