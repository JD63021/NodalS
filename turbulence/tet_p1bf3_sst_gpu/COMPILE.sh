#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
SRC="$PWD/solver_tree/source/turbulence/sst_gpu_v2/source/puretet_profile5_eq5_hxt5b"
make -C "$SRC" -f Makefile.graddiv_blocklu -j"${JOBS:-2}" ARCH="${ARCH:-sm_86}" nodals_hxt5b_fp64_graddiv_blocklu
