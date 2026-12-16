#!/usr/bin/env bash
# Run from SPHEREX_OF12_POLY; no mesh generation.
source /opt/openfoam12/etc/bashrc
set -eo pipefail
export OMP_NUM_THREADS=1
N=$(foamDictionary system/decomposeParDict -entry numberOfSubdomains -value)
if [ -d processor0 ]; then
    echo 'Existing decomposition detected; reusing it. For changed initial dictionaries, run decomposePar -allRegions -force first.'
else
    decomposePar -allRegions > log.decomposePar 2>&1 || { tail -80 log.decomposePar; exit 1; }
fi
mpirun -np "$N" --map-by core --bind-to core foamMultiRun -parallel 2>&1 | tee log.foamMultiRun
