#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p ../build
case "${1:-gpu}" in
 gpu) out=../build/libthermal_t8_gpu.so; if [[ ! -f "$out" || thermal_bic.cpp -nt "$out" ]]; then "${NVCC:-nvcc}" -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC thermal_bic.cpp -o "$out"; fi ;;
 cpu) out=../build/libthermal_t8_cpu.so; if [[ ! -f "$out" || thermal_bic.cpp -nt "$out" ]]; then "${CXX:-g++}" -O3 -std=c++17 -shared -fPIC thermal_bic.cpp -o "$out"; fi ;;
 *) echo 'backend must be cpu or gpu' >&2; exit 2;;
esac
