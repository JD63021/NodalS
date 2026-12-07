#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
backend=${1:-cuda}
[[ $backend == cuda || $backend == host ]]
test -f build_h492/source/pcd_export.cpp
test -f source/h496_zs_q1.hpp || { echo 'Run PREPARE_H496.py first'; exit 2; }
mkdir -p build_h496/source
cp -a build_h492/source/. build_h496/source/
cp source/h496_inlet_base.hpp build_h496/source/h481_inlet.hpp
cp source/h496_zs_q1.hpp build_h496/source/h485_mapped.hpp
python3 source/h496_transform.py
if [[ $backend == cuda ]]; then
 "${NVCC:-nvcc}" -x cu -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_86}" --expt-relaxed-constexpr -shared -Xcompiler=-fPIC build_h496/source/h470c_aux.cpp -lsuperlu -ldl -o libh496_aux_cuda.so
else
 g++ -O2 -std=c++17 -shared -fPIC build_h496/source/h470c_aux.cpp -lsuperlu -ldl -o libh496_aux_host.so
fi
${CXX:-g++} -O3 -std=c++17 build_h496/source/pcd_export.cpp -lsuperlu -ldl -o pcd_export_h496
cp source/h496_inlet.json build_h496/DEVELOPED_INLET_ID.json
python3 - <<'PY'
from pathlib import Path
s=Path('RUN_H492.py').read_text().replace('RUN_50D_H492.py','RUN_50D_H496.py').replace('build_h492/DEVELOPED_INLET_ID.json','build_h496/DEVELOPED_INLET_ID.json').replace('source/h491_developed.json','source/h496_inlet.json').replace('libh491_aux_','libh496_aux_').replace('H492_BACKEND','H496_BACKEND').replace('RUN_H492.py cases/','RUN_H496.py cases/')
s='\n'.join(l for l in s.splitlines() if 'H491 auxiliary inlet changed' not in l)+'\n'
s=s.replace("if profile=='mapped_q1':", "if profile!='mapped_q1':raise ValueError('H496 expects mapped_q1')\nif profile=='mapped_q1':\n import json,hashlib\n identity=json.loads((root/'source/h496_inlet.json').read_text())\n if hashlib.sha256((root/s['mesh']).read_bytes()).hexdigest()!=identity['mesh_sha256']:raise ValueError('Mapped reference mesh mismatch: rerun PREPARE_H496 and rebuild')\n if hashlib.sha256((root/'source/h496_zs_q1.hpp').read_bytes()).hexdigest()!=identity['header_sha256']:raise ValueError('Inlet header changed: rerun PREPARE and rebuild')")
Path('RUN_H496.py').write_text(s)
s=Path('RUN_50D_H492.py').read_text().replace('pcd_export_h492','pcd_export_h496').replace('build_h492/DEVELOPED_INLET_ID.json','build_h496/DEVELOPED_INLET_ID.json')
Path('RUN_50D_H496.py').write_text(s)
PY
printf '%s\n' 'H496 build complete. H492 unchanged.'
