# NodalS-lite multi-GPU — DD6_BLOCK integration baseline

This sibling module preserves the existing two-GPU DD6 coupled-MCGS solver.
It is the starting point for porting the optimized single-GPU NodalS-lite
kernels, not yet a distributed implementation of those optimizations.
The single-GPU reference remains in `../nodals_lite/`.

## Current implementation

- P1/BF3 velocity, continuous P1 pressure with PSPG, P1 k-tau SST.
- Two process-based GPU workers, owner-row host sparse assembly and halo exchange.
- Four additive coupled nodal MCGS sweeps, raw 3x3 nodal inverse for momentum;
  symmetric nodal inverse Q for the Schur approximation C+BQB^T.
- Distributed pressure PCG with overlapping additive Schwarz, local FP32 PMIS
  and two indicator coarse modes; distributed FP64 scalar BiCGStab/Jacobi.
- Current pressure hierarchy rebuilt every cycle; host-mediated matrix routing
  and setup remain. This is not a fully GPU-resident distributed solver.
- Potential-flow initialization, checkpoints, VTU, independent live GUI.
- Original quadrature and FP64 wall law; Sudo case uses grad-div/SUPG/PSPG=1.

The earlier DD6 run on the 455,030-tet Sudo bend reached iteration 400 with
kinematic pressure drop 27.30758189, BF3 divergence RMS 19.9812487 1/s,
bend-exit intensity 0.049111195, normalized Sudo RMSE 0.0363133.
The single-GPU NodalS-lite reference reproduced these quantities closely and
averaged 0.698227 s/production iteration over its last 50 iterations.
These are previously observed results, not a new regression of this package.

## Build

From this module directory (Linux, NumPy, SciPy, CUDA toolkit and two NVIDIA GPUs):

```bash
bash BUILD_DD6.sh gpu
```

Default architecture sm_86; override `NVCC`/`CUDA_ARCH` as required. Pinned AMG
source and checksum manifest are included. CPU regression uses a different
pressure preconditioner and two CPU workers; it is not a CUDA validation.

```bash
bash BUILD_DD6.sh cpu
bash RUN_DD6.sh cases/dd6_block_cpu.case --iterations 3 --output /tmp/dd6_lite_cpu_test
```

## Run on the previously validated Sudo mesh

The exact production mesh and partition are not committed. On the original
workstation, use the supplied `IMPORT_LOCAL_DD6_DATA.py` script to copy those
files from the existing DD6_BLOCK installation (no results or checkpoints copied).
Alternatively generate a new mesh using `PREPARE_SUDO90_DD6.py` and Gmsh;
regeneration need not produce identical connectivity.

```bash
python IMPORT_LOCAL_DD6_DATA.py --source ~/Downloads/NODALS_DD6_BLOCK
xdg-open cases/sudo90_delaunay_y50.case
bash RUN_DD6.sh cases/sudo90_delaunay_y50.case --devices 0 1
# independent terminals, same module directory:
bash RUN_DD6_MONITOR.sh --case cases/sudo90_delaunay_y50.case
bash POST_SUDO90_DD6.sh
```

Plotting requires VTK, NumPy and Matplotlib. Historical comparison VTUs are
optional and deliberately excluded. For shell-sphere use `cases/shellsphere_dd6.case`
with the corresponding local mesh and partition. Optional 1.7M case is copied to
`local_cases/` only when available. `python POST_DD6.py` defaults to the latest
shell-sphere run; for other runs pass the run directory explicitly.

## Next porting steps (not implemented here)

1. Low-rank BF3 + shared stabilization moments and selectable full-local FP32.
2. Direct FP64 scalar reconstruction (S1) and dedicated viscosity projection
   (S2), preserving global owner-row accumulation/normalization.
3. Persistent subdomain AMG with current Schur operator and frozen preconditioner
   for ten outer cycles. Keep interface topology consistent.
4. Two-cycle matrix/field comparison and full fresh-start Sudo validation.
5. 1.735M shell-sphere capacity and timing benchmarks, then reduce host routing.

No analytical quadrature or additional VMS stress terms are enabled. The
unsuccessful structural-signature momentum cache is not adopted. Historical
experiment scripts and two small mesh fixtures are retained for regression.
