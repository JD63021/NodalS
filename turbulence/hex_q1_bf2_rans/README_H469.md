# H469a — first native CUDA monolithic PCD backend

This is an additive overlay for the uploaded NODALS_HEX_BF2_H468_MINIMAL tree (either source-only or full archive). No original source file or case is changed. H468 remains the CPU reference. Native CUDA is the default H469 backend; host-emulation must be selected explicitly. **NVCC and CUDA hardware were unavailable during packaging. The C++ host branch and original CPU exporter compiled and were exercised; CUDA build/runtime and performance remain unverified.**

## Build/run (Ubuntu)

From the extracted H468 root:

```
bash BUILD_CPU.sh
CUDA_ARCH=sm_86 bash BUILD_H469.sh cuda
xdg-open cases/H469_SMOKE_RE1M_B.case
python3 RUN_H469.py cases/H469_SMOKE_RE1M_B.case
python3 POST_H469.py
```

Optional `NVCC=/usr/local/cuda-12.2/bin/nvcc` (or actual installed path) and `CUDA_ARCH=sm_80` for A100. Dependencies: original H468 g++/libsuperlu-dev/numpy/scipy/numba, NVCC and compatible host compiler/driver. No PETSc, CuPy, or commercial library required. Smoke cases cap at 2 additional nonlinear updates, so H468 exit 2 is expected and does NOT mean convergence. The FGMRES history must show `backend=cuda`, finite residuals, independent residual audit <1e-7 and reasonable drops. To reproduce host tests: `bash BUILD_H469.sh host; H469_BACKEND=host python3 RUN_H469.py cases/H469_SMOKE_RE1M_B.case`.

## What is ported

The CPU exporter still performs all BF2/geometry, wall, SST, physical SUPG, and matrix assembly exactly as H468. Its standard binary CSR exchange is consumed by a persistent native shared library. Native device kernels: block-CSR H application, 3x3 nodal block MCGS (2 forward/backward pairs by default; 8 node colors), weighted double-pass right-preconditioned FGMRES(30), PCD with Mp/Kp one AMG V-cycle each, auxiliary outlet restriction and extension, positive Schur S0=C+B diag(Apre)^(-1) B^T, optional Schur PCG, true residual multiplicative correction and continuity line search. Supports A, B, C and insidefinal/postline; uses actual H for all residuals. The preconditioner in C uses Apre, not physical A/G. Auxiliary AMG uses weighted Jacobi; Schur uses native symmetric *colored* GS. M/K hierarchies and work vectors retained; S0 values formed with inherited native sparse product and hierarchy rebuilt each outer. Native hierarchy uses existing H23 aggregation (not the exact SciPy aggregation), hence iteration counts are not expected to match H468 bitwise. The Python bridge independently verifies true residuals using exported physical A,G,D,C; no Python linear solves.

Still host-side: finite element assembly, SST scalars and wall treatment, pressure-space convection-diffusion assembly, matrix transfer through files, AMG seed/aggregation, inverse of 3x3 blocks, scalar Krylov dot/rotation control and independent diagnostic SpMV. Native solve stores Krylov vectors on device; reductions currently synchronize scalar values. This is a hybrid bring-up, not full GPU RANS, not a speed benchmark. Preserve full BF2 mapped derivatives, weak direct_qp viscosity, strong projected viscosity, physical pressure unconstrained, and wall-only grad-div 0.1 during later assembly port.

## Cases and tested results

See evidence/H469_host_smoke/summary.json and logs. Four cases with two nonlinear updates each, eight linear solves; all met 0.1 FGMRES drop. Host emulation only. No nonlinear convergence or high-Re GPU validation claimed. First test GPU straight B, then rotated A and bend B, then C. H469_RE1M_B.case is the full continuation from fresh start. H469_RE100M_B_resume80.case requires original full archive checkpoint; it requests 10 additional updates starting from iteration 80 and is NOT tested here. Use new output prefix H469_ to avoid mixing CPU and GPU runs. `POST_H469.py [run_directory]` selects latest H469 results by default, reports Moody/quarter histories, physical divergence/flux diagnostics and native work. Checkpoint settings and other H468 controls are editable in .case.

Supported current preconditioner controls: block_true, unrotated, pcd_inner_rtol=0, aux_smoother=jacobi, schur_smoother=sgs, schur_inner_rtol=0 or e.g. .01, positive aux_cycles, insidefinal/postline. Unsupported old experimental paths fail explicitly rather than silently falling back. 
