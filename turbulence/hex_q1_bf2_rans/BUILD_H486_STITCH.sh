#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
backend=${1:-cuda}
[[ $backend == cuda || $backend == host ]]
test -f source/h486_developed.hpp || { echo 'Run STITCH_H486.py first'; exit 2; }
test -f build_h485/source/pcd_export.cpp
mkdir -p build_h486/source
cp -a build_h485/source/. build_h486/source/
cp source/h486_developed.hpp build_h486/source/h485_mapped.hpp
# Same H481Inlet struct and request ABI. Only velocity evaluation changes.
python3 - <<'PY'
from pathlib import Path
p=Path('build_h486/source/h481_inlet.hpp');s=p.read_text().replace('"mapped_p1"','"mapped_q1"').replace('H485_MAPPED vertices=161 triangles=288','H486_MAPPED_Q1').replace('source=archived_P1','source=developed_Q1');p.write_text(s)
PY
if [[ $backend == cuda ]]; then
 "${NVCC:-nvcc}" -x cu -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_86}" --expt-relaxed-constexpr -shared -Xcompiler=-fPIC build_h486/source/h470c_aux.cpp -lsuperlu -ldl -o libh486_aux_cuda.so
else
 g++ -O2 -std=c++17 -shared -fPIC build_h486/source/h470c_aux.cpp -lsuperlu -ldl -o libh486_aux_host.so
fi
g++ -O3 -std=c++17 build_h486/source/pcd_export.cpp -lsuperlu -ldl -o pcd_export_h486
cp source/h486_developed.json build_h486/DEVELOPED_INLET_ID.json
