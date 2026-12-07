#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
backend=${1:-cuda}; target=${2:-h492}
[[ $backend == cuda || $backend == host ]] || { echo 'Usage: BUILD_FROZEN_HEX.sh [cuda|host] [h492|h493|h496|h485|h486|h484|h483|h481|h479|all]'; exit 2; }
CXX=${CXX:-g++}; NVCC=${NVCC:-nvcc}; CUDA_ARCH=${CUDA_ARCH:-sm_86}
lib(){ local stage=$1 unit=$2 name=$3; local f="build_h${stage}/source/${unit}.cpp"; test -f "$f"; if [[ $backend == cuda ]]; then "$NVCC" -x cu -O3 -std=c++17 -arch="$CUDA_ARCH" --expt-relaxed-constexpr -shared -Xcompiler=-fPIC "$f" -lsuperlu -ldl -o "lib${name}_cuda.so"; else "$CXX" -O2 -std=c++17 -shared -fPIC "$f" -lsuperlu -ldl -o "lib${name}_host.so"; fi; }
driver(){ "$CXX" -O3 -std=c++17 "build_h$1/source/pcd_export.cpp" -lsuperlu -ldl -o "pcd_export_h$1"; }
common(){ lib 478 h471b_scalar h478_scalar; lib 479 h472_pcd h479_pcd; }
modern(){ lib 483 h470_volume h483_volume; lib 481 h471a_wall h481_wall; }
aux(){ lib "$1" h470c_aux "h${1}_aux"; }
old479(){ lib 478 h470_volume h478_volume; lib 478 h470c_aux h478_aux; lib 478 h471a_wall h478_wall; driver 478; }
common
case "$target" in
h492|h493) modern; aux 491; driver 491; driver 492; if [[ $target == h493 ]]; then driver 493; fi;;
h496) modern; aux 496; driver 496;;
h485|h486|h484|h483) modern; n=${target#h}; if [[ $n == 483 ]]; then aux 481; else aux "$n"; fi; driver "$n";;
h481) lib 478 h470_volume h478_volume; lib 481 h471a_wall h481_wall; aux 481; driver 481;;
h479) old479;;
all) modern; old479; aux 481; driver 481; driver 483; for n in 484 485 486 491 496; do if [[ -f build_h$n/source/pcd_export.cpp ]]; then aux "$n"; driver "$n"; fi; done; driver 492; if [[ -f build_h493/source/pcd_export.cpp ]]; then driver 493; fi;;
*) echo "Unknown target: $target" >&2; exit 2;;
esac
