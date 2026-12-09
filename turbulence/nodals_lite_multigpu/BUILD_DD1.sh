#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-gpu}
# Existing DD0 build remains the unchanged assembly reference.
bash BUILD.sh "$mode"
if [[ $mode == gpu ]]; then
  "${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC,-pthread -DSMP_PMIS src/dd1_native.cpp -o build/libdd1.so
else
  "${CXX:-g++}" -std=c++17 -O3 -shared -fPIC src/dd1_native.cpp -o build/libdd1.so
fi
