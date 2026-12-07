#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
backend=${1:-cuda}
[[ $backend == cuda || $backend == host ]]
test -f source/h491_developed.hpp || { echo 'Run STITCH_H491.py first'; exit 2; }
test -f build_h485/source/pcd_export.cpp
mkdir -p build_h491/source
cp -a build_h485/source/. build_h491/source/
cp source/h491_developed.hpp build_h491/source/h485_mapped.hpp
# Same H481Inlet struct and request ABI. Only velocity evaluation changes.
python3 - <<'PY'
from pathlib import Path
p=Path('build_h491/source/h481_inlet.hpp');s=p.read_text().replace('"mapped_p1"','"mapped_q1"').replace('H485_MAPPED vertices=161 triangles=288','H491_MAPPED_Q1').replace('source=archived_P1','source=developed_Q1');s=s.replace('H485 Sudo archived profile requires +X inlet and radius 0.5','H491 square profile requires +X inlet and half width 0.5')
start=s.index('inline V h481_start(')
s=s[:start]+'''inline V h481_start(V x,V dir){if(!std::getenv("H481_ENAYET_START"))return dir;double R=h481_env("H481_BEND_RADIUS",3.375);double th=x[0]<=0?(x[1]<R?0.:acos(-1.)):atan2(x[0],R-x[1]);double U=h481_env("H481_BULK",1.);return {{U*cos(th),U*sin(th),0.}};}\n'''
p.write_text(s)
PY
if [[ $backend == cuda ]]; then
 "${NVCC:-nvcc}" -x cu -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_86}" --expt-relaxed-constexpr -shared -Xcompiler=-fPIC build_h491/source/h470c_aux.cpp -lsuperlu -ldl -o libh491_aux_cuda.so
else
 g++ -O2 -std=c++17 -shared -fPIC build_h491/source/h470c_aux.cpp -lsuperlu -ldl -o libh491_aux_host.so
fi
g++ -O3 -std=c++17 build_h491/source/pcd_export.cpp -lsuperlu -ldl -o pcd_export_h491
cp source/h491_developed.json build_h491/DEVELOPED_INLET_ID.json
