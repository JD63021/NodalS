#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-gpu}
bash BUILD_DD3.sh "$mode"
if [[ $mode == gpu ]]; then
  "${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC src/dd4_native.cpp -o build/libdd4.so
else
  "${CXX:-g++}" -std=c++17 -O3 -shared -fPIC src/dd4_native.cpp -o build/libdd4.so
fi
