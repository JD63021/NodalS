# NodalS-lite — single-GPU tetrahedral SST RANS

Research milestone validated on 9 December 2026. This is a separately maintained
single-GPU solver, not a replacement for the existing NodalS P1+BF3/P0 or SST modules.
It uses continuous P1 pressure with PSPG and a P1 velocity space corrected by BF3
face bubbles for integrated wall impermeability; k and reciprocal omega (tau)
use P1 scalar transport. The supported benchmark has one inlet, one outlet and
one wall. It is not a validated general multi-patch or multi-GPU solver.

## Validated configuration

- Low-rank BF3 basis transformation, shared stabilization moments, optimized P1 interior assembly.
- `bf3_precision=full32`: local dynamic BF3 wall-volume integration in FP32,
  geometry construction and global accumulation FP64; original FP64 Spalding wall law.
- S1 direct physical velocity reconstruction and element-constant hoisting in FP64 scalar assembly.
- S2 dedicated FP64 eddy-viscosity projection, cached mass-lumped denominator.
- Original 4/27-point quadrature; grad-div, SUPG, PSPG multipliers all 1.
- Coupled momentum MCGS, one SIMPLE correction per outer iteration, PMIS-AMG
  preconditioner rebuilt every 10 outer iterations; current Schur matrix rebuilt
  each iteration. Extra residual-based VMS cross and quadratic stress terms off.
- No analytical-quadrature experiment, lagged physical operator or distributed assembly.

## Measured Sudo bend milestone

455,030 tetrahedra, 88,302 nodes, nominal wall-centroid y+ 50, Re 59,740,
1 RTX 3060 12 GB, 400 outer iterations from the saved iteration-zero potential field.
Mean production time over iterations 351–400: **0.698227 s/iteration**.
Original serial two-cycle benchmark: 1.983151 s warm production iteration;
this is a cross-session comparison (~2.84x), not a controlled full-run A/B test.
Separate diagnostic reassembly mean: 0.316676 s when measured, not included in production.
40 AMG builds (1,11,...,391); zero pressure misses; 149 reported scalar misses.

| Metric | Original two-GPU DD6 it400 | NodalS-lite it400 |
|---|---:|---:|
| Kinematic pressure drop | 27.30758189 | 27.3096 |
| Kinematic wall shear | 0.224974163 | 0.224981338 |
| Mean y+ | 52.9061501 | 52.9069098 |
| BF3-inclusive divergence RMS (1/s) | 19.9812487 | 19.9814290 |
| P1-only divergence RMS (1/s) | 12.7187067 | 12.7186289 |
| Bend-exit secondary intensity | 0.049111195 | 0.049111212 |
| Matched decay beta | 0.213209 | 0.213207 |
| Normalized RMSE against Sudo | 0.0363133 | 0.0363127 |

The comparison demonstrates agreement for this benchmark; extreme anisotropy,
other geometries and larger multi-GPU simulations remain separate validation tasks.

## Build and use

From this module directory (Linux, Python with NumPy/SciPy, C++17 compiler,
CUDA toolkit and supported NVIDIA GPU; Matplotlib for monitoring):

```bash
CUDA_VISIBLE_DEVICES=0 bash BUILD_SCALAR_S2.sh gpu
```

`NVCC` and `CUDA_ARCH` can be set in the environment; default arch is `sm_86`.
The build checks the pinned upstream AMG sources and runs the projection audit.
The original S2 and S1 experimental runners and comparison switches are retained.

To reproduce the validated production run, supply the original DD6 run directory
containing `case.json`, the referenced mesh NPZ and the **iteration-zero**
`potential.npz`. The original 455k mesh/field and external Sudo plotting assets
are intentionally not committed; this benchmark is not turnkey from a clean clone.
The `--original` option accepts the original run directory; by default it uses
the historical local DD6 directory. The preparation script verifies mesh size
and inlet velocity, and optionally checks the original converged checkpoint's geometry.

```bash
python PREPARE_SUDO_AMG10.py --original /path/to/original/dd6/run
xdg-open cases/sudo90_amg10.case
CUDA_VISIBLE_DEVICES=0 bash RUN_SUDO_AMG10.sh
# Separate terminal, from this module:
bash RUN_SUDO_MONITOR.sh
# Numeric diagnostics without external plotting assets:
python POST_SUDO_AMG10.py /path/to/new/run
# Full plots require the original DD6 Sudo postprocessor in ~/Downloads/NODALS_DD6_BLOCK:
bash POST_SUDO_AMG10.sh
```

The small rotated-mesh NPZ and its checkpoint are intentionally retained as
CPU regression fixtures (not production data). For CPU audit:

```bash
bash BUILD_SCALAR_S2.sh cpu
python BENCH_SUDO90_SCALAR_S2.py --backend cpu --case cases/scalar_s2_cpu.case
```

This CPU test uses the legacy AMG backend. See `README_SCALAR_S1.md`,
`README_SCALAR_S2.md`, `README_FULL32.md` and `README_SUDO_AMG10.txt` for the
original experiment-specific implementation details. The latter historical notes
predate the successful GPU full-run validation summarized above.
