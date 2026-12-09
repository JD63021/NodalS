# M6G2 — host allocation lifetime and CSR graph optimization

Baseline: M6G1, with 16 wall threads and packed distance storage. No CUDA/C++
changes, no numerical formulation changes, no AMG policy changes. Default
`host_lean=true` in run_general.py and SCALE.py; `--host-reference` restores
M6G1 host storage and lifetime decisions (profiling remains enabled).

Changes:
- Shared B/D connectivity, bool-valued graph templates, FP64 numerical arrays
  allocated separately, shared graph for scalar assemblies.
- Stream the three static compact momentum component-row passes into the
  final diagonal/cross CSR arrays, instead of retaining all row matrices and
  stacking temporary CSR blocks. Keeps cross matvec ordering unchanged.
- Use boolean Schur symbolic graph, share its CSR index buffers between
  the C contribution and S, and use bounded-chunk C-to-S mapping (int32
  slots when possible).
- Bounded structural momentum coloring verification, avoiding global
  nonzero coordinate arrays. Chunk tetrahedron orientation and expand only
  actual wall tets when building wall keys.
- Release finished momentum operators immediately after SIMPLE, before
  scalar assembly and diagnostic reassembly.
- Process RSS and cumulative HWM snapshots at host setup and native phase
  boundaries, including per-production-cycle RSS. These are snapshots, not
  exact local phase peaks; HWM is cumulative and malloc may retain pages.

Build `bash BUILD.sh gpu` (unchanged CUDA source, original pinned PMIS import).
Run matched compact segregated scaling with and without `--host-reference`:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python SCALE.py --backend gpu --mode segregated --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --momentum-sweeps 4 --momentum-moments --compact-walls --compact-segregated --wall-threads 16
python POST_SCALE.py
```

CPU checks: operator parity (both full and compact) exact in local CPU audit;
rotated compact cases 960, 7680 and 61440 tets with legacy AMG + direct Schur
produce bitwise identical final u,p,k,tau,nut for reference/lean. 61440 tets:
430.80 -> 393.74 MB peak process RSS, 6.505 -> 6.303 s two-cycle loop
(single run each, not a GPU prediction). Coupled/full segregated CPU
960-tet two-cycle runs also pass. CUDA integration and large-mesh host memory
benefit must be measured on the workstation. CPU process RSS includes native
CPU buffers; cannot directly compare it to GPU-mode host memory.

Remaining G3 work: BC slicing/index maps, batched nodal block inversion,
shared assembly/solve device matrices, native parallel host work. Do not
infer phase-local peaks from HWM or assume host allocator RSS is immediately
returned to OS. No 8M run in this milestone.
