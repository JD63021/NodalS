# M6PMIS: original NodalS AMG adapter

Base: M6BC, retaining the optimized tetrahedral operators, old AMG and both SIMPLE schedules.
Original source: JD63021/NodalS, commit 4a91d8dde75264546b8595ad3b3ab981e87779f1.
`BUILD.sh gpu` invokes `IMPORT_NODALS_AMG.sh`: reads the pinned commit from a local clone supplied via `NODALS_REPO`, or fetches that commit from GitHub. It exports the serial CUDA directory and extracts the arbitrary-CSR hierarchy and GPU AMG implementation. The original mesh-specific wrappers are excluded; PMIS, interpolation, parallel host PtAP, and CUDA V-cycle algorithms are unchanged. No changes are written to the upstream repository. The source is not embedded in this tarball: the import requires the pinned commit in a local repo or internet access.

## Build and fixed-cycle benchmark

```sh
bash BUILD.sh gpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python SCALE.py --backend gpu --mode both --rings 2 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi
python POST_SCALE.py
```

The first tiny case in the sweep is an integrated check; each subsequent simulation runs exactly two nonlinear/SIMPLE cycles. `--smoother mcgs` selects symmetric MCGS, `--smoother l1jacobi` selects L1 Jacobi. Each run has its own generated editable JSON `.case`. `--amg-backend legacy --amg-refresh lagged --direct-schur` isolates lagging without PMIS. `--legacy` selects the old assembly and AMG for comparison. `--lagged-fine` holds the entire AMG snapshot fixed; otherwise only the fine FP32 matrix, diagonal and L1 norm are refreshed, with coarse matrices frozen. FP64 PCG always uses the current Schur operator; nonpositive curvature and preconditioned dot products are errors. `--amg-rebuild-every N` rebuilds the complete PMIS hierarchy every N nonlinear cycles; 0 holds coarse levels indefinitely. For benchmarking 0 is intentional, not a recommendation for all converged RANS runs.

Default terminal size 128, PMIS theta .25, ext+i pmax 8, one smoother sweep pre/post, Jacobi omega .7. For the different off-diagonal signs in PSPG Schur, Jacobi PCG suitability must be verified; symmetric MCGS or L1 Jacobi are alternatives, not silent fallbacks. Tiny matrices below the terminal size use an identity transfer plus exact terminal inverse.

Direct Schur: sorted shared nodal B pattern, a cached Boolean B*B^T union PSPG graph and cached PSPG scatter locations. One thread per output entry computes the common-node contraction, no sparse intermediate BQ. The current operator is uploaded for FP64 PCG. The PMIS session and FP32 AMG device arrays persist; fine refresh copies current values and smoother denominators from host. Host BC elimination, static matrix storage, host CSR packing, temporary Schur and SIMPLE buffers, and all nine momentum blocks remain. No memory segregation yet. Initial PMIS construction is parallel host work; no claim of full device-resident setup. Timing labels include PMIS setup+upload and refresh; `simple_native_total` overlaps the PMIS times, so do not sum it again. Retained AMG buffers counted alongside transient tracked buffers; excludes CUDA runtime/context/allocator overhead and untracked host allocations. Report operator and grid complexity, pressure misses, PCG iterations and separate cycle times.

## Verification status

CPU build and prior M6BC audits passed. Direct block Schur against independent SciPy: diagonal relative 1.21e-16, block 1.97e-16, zero symmetry defect for synthetic SPD input. Both coupled and segregated rotated legacy-AMG runs executed exactly two cycles on 960 and 7680 tetrahedra. The original PMIS source was reviewed using the connected GitHub repository, but the pinned source import and CUDA compilation cannot be executed in the authoring environment (no GitHub network access or nvcc). PMIS convergence, positivity, CUDA build and GPU scaling are pending. CPU build deliberately does not select the PMIS GPU backend.
