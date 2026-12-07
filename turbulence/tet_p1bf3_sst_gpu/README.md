# NodalS: native CUDA tetrahedral SST RANS

Source-only research milestone, 2026-12-07. The archived solver layout is retained
intentionally so that the tested compilation and case routing paths do not change.
This is an isolated snapshot, not a replacement for the other NodalS solvers.

## Formulation
- Tetrahedral P1+BF3 velocity and P0 pressure; native CUDA coupled momentum/pressure.
- SST k-omega and reciprocal k-tau; selectable wall tangential CIP, SUPG and grad-div.
- Baseline wall method: `averaged_nodal_mean_bf3`. Area-weighted nodal normal
  projection retains two nodal tangential directions; BF3 enforces zero integrated
  normal flux per planar wall triangle. Pointwise planar impermeability is not claimed.
- The pre-existing `mean_bf3` and `exact_face_nodal` options are retained in source;
  exact-face mode is not established here as a general curved-wall production method.
- The uncompiled optimized eigenvector addon and standalone divergence-free lifting
  are intentionally NOT included.

## Build and run
From this directory, on a CUDA workstation (adjust ARCH and JOBS if needed):

```sh
ARCH=sm_86 JOBS=2 bash COMPILE.sh
xdg-open PIPE_NODAL_TAU_AVG.case
bash RUN_NODAL.sh PIPE_NODAL_TAU_AVG.case
bash POST_NODAL_F2.sh PIPE_NODAL_TAU_AVG
# Independently reopen convergence monitor:
PYTHONNOUSERSITE=1 bash GUI_NODAL.sh PIPE_NODAL_TAU_AVG
```

Supply the mesh/profile files referenced by the selected case before running.
Meshes, generated profiles, checkpoints and simulation outputs are intentionally
not committed. Copy the matching inputs from the validated local run kit. The
Re1M symmetric mesh generator needs the original mesh as an argument; the
Re10M, Re100M and Re1B generators can be run directly with Python, NumPy and SciPy.
The Sudo cases require the corresponding mesh and inlet profile from the local
bend kit; external reference curves and bend-specific plotting assets are not
bundled in this source snapshot. The optional host tests also require the input
meshes named in the tests. The solver, core pipe postprocessing and GUI scripts
are included. For launch snapshots, see CASE_PROVENANCE.md.

## Validation scope
Historical workstation results for the averaged method (not fresh CI results):
- Re1M k-tau, iteration 500: whole applied wall error +2.725%, pressure error
  +7.477%; last-quarter wall error -2.146% versus smooth-pipe Moody reference.
- Re100M k-tau, iteration 500: whole applied wall error +6.299%, pressure error
  +9.299%; last-quarter wall error -0.469%, slope error +0.028%.
- Re1B is an extreme numerical stress test, not a validated physical operating
  condition. At iteration 760 the wall and pressure errors were about +41%;
  persistent tau limiting was observed. No accuracy claim is made for it.
- Sudo bend: both SST variants were exercised; normalized k-tau decay fit beta
  about 0.1986 versus experimental fit 0.1913 (historical fit protocol).
- High-Re pipe runs use artificial incompressible scaling; the corresponding
  velocities are not realistic for the stated air-like kinematic viscosity.
- Legacy independent wall diagnostics can fail at extreme Re with automatic
  centroid sampling. Preserve the launch audit controls; use F2 production
  traction postprocessing. Disabling that diagnostic does not disable BF3.

No binaries or solver results are stored in Git. CUDA compilation and nonlinear
validation refer to the original workstation runs, not a newly built CI artifact.
