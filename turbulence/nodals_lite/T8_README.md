# T8 first milestone: native scalar BiCGStab for turbulent CHT

Branch: experimental/nodals-lite-thermal-gpu, baseline ec88f3a.

This kit is additive. The existing T7 CPU assembly and sparse LU implementation
are not modified. `run_cht_t8.py` is a derivative of the verified T7 driver,
with only the physical (free solid temperature) solve replaced by
`thermal_linear_t8.solve_compare`. Both T4-limit calculations still use CPU LU.
This first milestone is deliberately **CPU assembly + native GPU solve**, not
GPU element assembly. All fluid BF3/SUPG, solid conduction and interface terms
are identical to T7. No new flow or mesh generation is required.

Default case uses the existing Re=44001 k-tau checkpoint with a 10 mm stainless
steel annulus, 10000 W/m3 heat source, and insulated solid exterior/end surfaces.
If reproducing on another machine, edit flow_run to a local checkpoint.

## Run

    xdg-open cases/thermal_T8_cht.case
    CUDA_VISIBLE_DEVICES=0 bash RUN_CHT_T8.sh cases/thermal_T8_cht.case
    python POST_CHT_T8.py cases/thermal_T8_cht.case

Optional plot: add --plot to postprocessor. First run compiles only the new
thermal library; subsequent runs reuse it. NVCC and CUDA_ARCH environment
variables are honored (default nvcc, sm_86). No SST library rebuild occurs.

## Solver settings

- thermal_backend: gpu (CUDA) or cpu (same native C++ iteration for debugging).
- preconditioner: mcgs (default), jacobi (new native kernel), existing_jacobi
  (reuse a previously compiled A4 SST CUDA rans_bic kernel, with optional
  existing_library relative/absolute path). The existing SST rans_bic uses
  diagonal preconditioning, not GS. The existing_jacobi path is optional and
  its execution has not been tested locally.
- gs_sweeps: fixed number of forward/backward multicolor GS sweeps, starting
  from zero at every preconditioner application. This defines a fixed linear
  preconditioner suitable for BiCGStab. Coloring uses A union A^T structure
  to prevent simultaneous adjacent writes for nonsymmetric CHT operators.
- row_scale: divide each row and RHS by its diagonal before iteration.
- rcm: symmetric row/column permutation using reverse Cuthill-McKee.
- linear_rtol: 1e-9, linear_maxiter: 4000.

Native code holds CSR, iterates, vectors and preconditioner on device for the
whole solve; scalar dot products synchronize with host. Device-memory metric
counts allocated solver buffers only, not total CUDA context/VRAM usage.
The returned solution is unpermuted and checked against the unscaled original
matrix, and an independent CPU LU solve of the identical system. The output
reports scaled and unscaled true residuals, temperature parity, iteration count,
energy conservation and all T7 physical diagnostics. A failed iterative solve
is reported as FAIL (no automatic LU fallback). Iterative total time includes
library build on first invocation; native_s measures only the iteration phase.
CPU LU comparison is intentionally retained for this milestone, not production.

## Verification here

The new native C++ solver was compiled with g++ and tested on synthetic velocity
and eddy viscosity fields on the full 69,120 fluid + 92,160 solid tet mesh.
Both tests pass: axial-only field (BF3 coefficients zero) and synthetic transverse
perturbation activating all 7680 wall faces. These are algebraic tests, not
physical SST validation. The latter took 1268 iterations, true unscaled relative
residual 8.00e-10, relative temperature excess error 3.63e-10, maximum absolute
error 6.61e-9 K, 12 colors. CUDA toolkit/device not available in this environment;
GPU compilation and timing must be verified on the workstation. No GPU speedup
is claimed. The actual T7 result to recover is Nu=114.164685, solid Tmax=308.948344
K, outlet bulk T=303.063663 K, heat=137.713643 W.

Next: after testing actual GPU iterations and accuracy, port element and face
assembly to CUDA while retaining T7 as the independent CPU reference. Only then
consider larger meshes and shell/tube geometries. If iteration counts are too
high, investigate GS sweep count/ordering or stronger preconditioning separately.
