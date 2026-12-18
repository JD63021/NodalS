# NodalS-lite — single-GPU tetrahedral SST RANS

[Experimental PERF10 GPU solver and precision options](PERF10.md)

Version 2 research milestone validated on 9 December 2026. This is a separately maintained
single-GPU solver, not a replacement for the existing NodalS P1+BF3/P0 or SST modules.
It uses continuous P1 pressure with PSPG and a P1 velocity space corrected by BF3
face bubbles for integrated wall impermeability; k and reciprocal omega (tau)
use P1 scalar transport. The supported benchmark has one inlet, one outlet and
one wall. It is not a validated general multi-patch or multi-GPU solver.

## Validated v2 configuration

- Low-rank BF3 basis transformation, shared stabilization moments, optimized P1 interior assembly.
- `bf3_precision=full32`: local dynamic BF3 wall-volume integration in FP32,
  FP64 geometry construction and global accumulation. `wall_profile=split`
  separates BF3 volume, original FP64 Spalding wall state and FP64 traction.
- S1 direct velocity reconstruction, S3 specialized interior/wall scalar
  kernels (both FP64), and S2 dedicated FP64 viscosity projection with cached
  mass-lumped denominator.
- P1/P2 pressure caches retain invariant reduced CSR structures, B and its
  transpose/packed coefficients, and nodal block extraction positions.
  Numerical BC corrections, momentum/PSPG values, nodal inverses and the Schur
  matrix are still updated every iteration.
- Original 4/27-point quadrature; grad-div, SUPG, PSPG multipliers all 1.
- Coupled MCGS, one SIMPLE correction per outer iteration, scalar BiCGStab,
  PMIS-AMG rebuilt every 10 outer iterations (`amg_refresh_fine=false`).
- Extra residual-based VMS stresses and analytical-quadrature experiments off;
  no lagged physical operator or distributed assembly in this milestone.

## Measured Sudo bend validation

455,030 tetrahedra, 88,302 nodes, nominal wall-centroid y+ 50, Re 59,740,
1 RTX 3060 12 GB, 400 fixed outer iterations from the same saved iteration-zero
potential field. Mean timings over iterations 351–400, including periodic
AMG rebuilds but excluding separate diagnostic reassembly and output costs:

| Stage | v1 (ms) | v2 (ms) |
|---|---:|---:|
| Momentum assembly | 289.985 | 198.127 |
| Schur and BC preparation | 145.091 | 72.541 |
| Native SIMPLE (including AMG) | 78.870 | 80.304 |
| Scalar assembly | 103.146 | 43.709 |
| Scalar solves | 22.247 | 22.401 |
| Viscosity projection | 20.826 | 21.198 |
| **Complete production iteration** | **698.227** | **474.516** |
| Separate diagnostic reassembly | 316.676 | 228.016 |

**32.04% lower production time / 1.47x speedup over v1.** The original serial
warm two-cycle benchmark was 1.983151 s (~4.18x cumulative indicative speedup;
not a controlled full-run A/B test). In v2 the last-window mean with AMG reuse
was 456.576 ms (45 iterations), and with AMG rebuilding 635.978 ms (5).
Peak tracked GPU allocation 530.022 MB, approximately 1.165 GB per million
cells for this mesh, not total process VRAM. Retained host pressure cache
193.389 MB. These measurements do not establish large-mesh memory scaling.

| Metric at it400 | Original two-GPU DD6 | v1 | v2 |
|---|---:|---:|---:|
| Kinematic pressure drop | 27.30758189 | 27.3096 | 27.30960784 |
| Kinematic wall shear | 0.224974163 | 0.224981338 | 0.224981343 |
| Mean y+ | 52.9061501 | 52.9069098 | 52.9069103 |
| BF3-inclusive divergence RMS (1/s) | 19.9812487 | 19.9814290 | 19.9814291 |
| P1-only divergence RMS (1/s) | 12.7187067 | 12.7186289 | 12.7186289 |
| Bend-exit secondary intensity | 0.049111195 | 0.049111212 | 0.049111211 |
| Matched decay beta | 0.213209 | 0.213207 | 0.213207 |
| Normalized RMSE against Sudo | 0.0363133 | 0.0363127 | 0.0363127 |

Final absolute momentum and continuity residuals 5.584e-6 and 1.444e-8.
40 AMG builds (1,11,...,391), zero pressure misses, 143 reported scalar misses
(v1: 149). P1 cache builds/hits 5/1995, P2 1/399. See
[`validation/SUDO90_V2.md`](validation/SUDO90_V2.md) for additional details.
The runs used a fixed outer count; no claim of a universal convergence flag,
full-field identity, or validation on arbitrary geometries is made.

## Build and use

From this module directory (Linux, NumPy/SciPy, C++17 compiler, CUDA toolkit,
NVIDIA GPU; Matplotlib for monitoring):

```bash
CUDA_VISIBLE_DEVICES=0 bash BUILD_SCALAR_S3.sh gpu
```

`NVCC` and `CUDA_ARCH` may be set in the environment; default arch `sm_86`.
The build includes pinned AMG verification and numerical audits. For CPU
regression (legacy AMG, not a performance comparison):

```bash
bash BUILD_SCALAR_S3.sh cpu
python BENCH_SUDO90_SCALAR_S3.py --backend cpu --case cases/scalar_s3_cpu.case
```

The validated production run requires the original DD6 directory containing
`case.json`, the referenced mesh NPZ and the **iteration-zero** `potential.npz`.
The 455k production mesh, initial field and external reference assets are not
committed. The preparation script checks mesh size and inlet velocity and
optionally verifies geometry against the original checkpoint.

```bash
python PREPARE_SUDO_S3_FULL.py --original /path/to/original/dd6/run
xdg-open cases/sudo90_s3_full.case
CUDA_VISIBLE_DEVICES=0 bash RUN_SUDO_S3_FULL.sh
# Separate terminal, same module directory:
bash RUN_SUDO_S3_MONITOR.sh
# Numeric postprocessing (no external plotting assets needed):
python POST_SUDO_S3_FULL.py /path/to/new/run
# Latest-run numeric postprocessing and optional Sudo plots:
bash POST_SUDO_S3_FULL.sh
```

The default `--original` path is the historical DD6 run in ~/Downloads.
Full plots require the original DD6 Sudo references and VTK Python; earlier
solution overlays are optional. Checkpoints every 100 and VTUs every 10 are
independent settings. The two small rotated-mesh CPU regression fixtures are
retained; all generated production/build outputs are excluded.

Earlier benchmark runners and flags remain available. Experiment-specific
READMEs document historical tests and may predate the successful v2 GPU run.
Extreme anisotropy, larger geometries and multi-GPU optimization remain
separate tasks; the multi-GPU branch is not updated by this milestone.
