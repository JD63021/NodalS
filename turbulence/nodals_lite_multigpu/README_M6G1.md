# M6G1 — parallel exact wall distances and compact quadrature storage

Based on M6F. No changes to FEM, SST, momentum, Schur or PMIS mathematics.
- OpenMP parallel queries against the original read-only triangle BVH. Tree build remains serial. Explicit thread count (default 16), independent of OPENBLAS_NUM_THREADS and OMP_NUM_THREADS. Original serial function retained.
- Four distance values for an interior affine element and 27 for BF3 wall elements in light scalar quadrature mode. Int32 offset array, FP64 distances. Full/legacy scalar quadrature still uses dense 27 values/tet. The packed values and offsets are transferred to the scalar assembly kernel, not expanded on GPU. No persistent storage added.
- Dense storage is 216 bytes/tet. Packed storage is approximately 36+184*fwall bytes/tet (plus 4 bytes for the final offset). Savings apply to distance arrays, not necessarily total peak RSS/VRAM.
- Independent `WALL_SCALE.py` benchmark uses one mesh per size; runs fresh subprocesses sequentially; checks SHA256 over the used distances, reports actual threads, separate tree and query times (legacy reference reports combined tree+query), total, storage and peak RSS. Mesh generation and mask preparation excluded from query times. Uses full BF3 wall mask and light quadrature. It can use existing meshes with `--meshes`.
- Full two-cycle benchmark `SCALE.py`: `--wall-threads N` (default 16), `--dense-wall-distance`, `--wall-reference` (original dense serial calculation). Editable case keys: `wall_threads`, `packed_wall_distance`, `wall_distance_reference` (reference requires one thread and dense layout).
- CPU tests: exact distance parity on rotated 960-tet mesh, BF3 on/off and legacy/light/high stabilization/full quadrature; scalar operators and nut projection max relative error 0. Two full compact SST cycles, packed vs original dense: all checkpoint fields bitwise equal, zero pressure/scalar misses, CPU legacy AMG. Independent 960/7680-tet wall benchmarks tested 1/4/8/16/32 threads, hashes identical. Container CPU quota equivalent to four cores; timing is not representative of Ryzen 16-core performance. CUDA compilation/execution remains to be verified by user.

## Build
`bash BUILD.sh gpu` (imports pinned original NodalS PMIS as in M6F; includes all existing and new audits).

## Wall-only performance
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python WALL_SCALE.py --rings 16 20 25 --threads 1 4 8 16 32 --dense-reference`

## Full compact RANS benchmark
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python SCALE.py --backend gpu --mode segregated --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --momentum-sweeps 4 --momentum-moments --compact-walls --compact-segregated --wall-threads 16`
`python POST_SCALE.py`

Use `--wall-reference` for exact old setup path, or `--dense-wall-distance --wall-threads 16` to isolate storage from parallelism. No convergence-based stopping. Do not run 8M yet. Host matrix lifetimes and broader parallelization deferred to M6G2/G3.
