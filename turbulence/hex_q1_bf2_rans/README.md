# Experimental native GPU hex RANS solver

Frozen workstation source snapshots. This subtree is independent of the established NodalS tetrahedral solvers. H492 is the validated startup-optimized baseline; H493 (if present) is a separate SUPG continuation experiment, and H496 is the Zagarola–Smits-inspired inlet experiment. The source organization is intentionally left as validated. No CFD result directories or binaries are included.

## Method
Q1/Q1 stabilized hexahedra with dependent BF2 wall correction (zero integrated face-normal flux, not pointwise H(div)), SUPG and PSPG, SST k-omega / reciprocal k-tau, centroid Spalding traction, native GPU PCD/Schur and FGMRES, optional mixed-precision preconditioning. The driver uses host mirrors and static CPU assembly. H492 bypasses the unused legacy Schur hierarchy. The archived source snapshots are the actual build inputs, not successive source patches.

## Build / run (Ubuntu, C++17, SuperLU development headers, CUDA)
Set `CUDA_HOME` and `PATH` appropriately; `CUDA_ARCH=sm_86` is the RTX 3060 default. Install Python numpy, scipy, matplotlib and meshio in your own environment. All commands from this subtree.

```sh
CUDA_ARCH=sm_86 bash BUILD_FROZEN_HEX.sh cuda h492
xdg-open cases/H492_CHOI180_Y50_TAU.case
python3 RUN_H492.py cases/H492_CHOI180_Y50_TAU.case
# separate terminal
python3 LIVE_H492.py
python3 POST_H492.py
```

The generated inlet is frozen together with the driver and auxiliary backend. H496 can be built separately with `bash BUILD_FROZEN_HEX.sh cuda h496` and run with `RUN_H496.py cases/H496_SUDO90_Y50_TAU_ZS_Q1.case`. H493, if present, is built with target `h493` and run with its corresponding case. `all` builds the included historical validation drivers. Historical postprocessing overlays that refer to old workstation run directories may omit those unavailable curves. The source is not a clean-room rewrite and no claims of exact published CFD reproduction are made. For a new developed inlet, regenerate using the existing STITCH_H486.py or STITCH_H491.py tools, then the corresponding original BUILD script; after rebuilding H491, rebuild H492 and H493 as needed. For a different H496 profile, run PREPARE_H496.py then BUILD_H496.sh cuda. Do not use the frozen build to compile a changed generated header until its source snapshot has been updated. SHA256SUMS describes the original exported snapshot, not subsequent local edits.

## Recorded validation evidence
H492 Choi 43,200 hex, 20 outer updates, exit code 0, nonlinear change 9.22053e-4, continuity/momentum combined flow residual 2.60228e-4, k residual 7.17643e-6, tau residual 4.98405e-7, 536 FGMRES iterations, zero linear misses. Total wall clock 201.35 s vs 223.16 s for H491; retained driver buffers 494.75 vs 915.89 MiB. These are one workstation comparison, not a fresh verification of this export. Choi profile data are digitized experimental markers. Sudo secondary-flow amplitude remains underpredicted in both NodalS and our independent OpenFOAM simulations. H493 and H496 are experimental, not defaults. Keep the original NodalS CPU and tetrahedral code unchanged.
