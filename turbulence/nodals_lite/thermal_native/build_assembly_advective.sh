#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p ../build
backend=${1:-gpu}; out=../build/libthermal_assembly_advective_${backend}.so
if [[ ! -f "$out" || thermal_assemble_advective.cpp -nt "$out" || thermal_bic.cpp -nt "$out" ]]; then
 case "$backend" in
 gpu) "${NVCC:-nvcc}" -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC thermal_assemble_advective.cpp -o "$out";;
 cpu) "${CXX:-g++}" -O3 -std=c++17 -shared -fPIC thermal_assemble_advective.cpp -o "$out";;
 *) exit 2;;
 esac
fi
