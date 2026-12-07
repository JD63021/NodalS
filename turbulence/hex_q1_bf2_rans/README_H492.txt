H492 — focused native PCD startup optimization, based on the locally built H491 driver

Install into NODALS_HEX_BF2_H468_MINIMAL (the existing H491 working directory).
Do not run STITCH_H491 again. This patch copies the compiled-in inlet source
and inlet identity from build_h491 and reuses libh491_aux_cuda.so unchanged.

BUILD_H492.sh compiles only the host C++ driver. It does not invoke nvcc.
It creates build_h492/source, pcd_export_h492, RUN_H492.py, RUN_50D_H492.py.
PREPARE_H492.py selects the latest converged H491 Choi run, or --run PATH,
checks mesh and inlet identity, copies the launch settings to the new case,
clears restart_from for a fresh simulation, and sets the requested 1e-3
outer tolerance with early termination and skip_legacy_schur=true.
Existing source, binary, cases and results are left intact.

Native PCD + skip_legacy_schur=true:
  * no legacy SIMPLE Schur symbolic pattern or numerical matrix
  * no legacy AMG hierarchy or initial refresh
  * no premature momentum assembly before wall/turbulence/restart initialization
  * no unused host momentum coloring or host SIMPLE/FGMRES workspaces
  * no unused scalar FGMRES workspace in the host driver
Native M_p, K_p and S0 setup, host static FE assembly, wall-distance calculation,
GPU scalar/momentum/PCD methods, BF2, SST, FP32 options and all case controls
are retained. Positive diagonal check is retained. No physics changes.
Legacy code remains available in the source; the new bypass requires PCD_FAST,
PCD_PIPE and H476_SKIP_LEGACY_SCHUR. No ABI changes to existing CUDA libraries.

Commands:
  bash BUILD_H492.sh
  python3 PREPARE_H492.py
  xdg-open cases/H492_CHOI180_Y50_TAU.case
  python3 RUN_H492.py cases/H492_CHOI180_Y50_TAU.case
  .venv_post/bin/python LIVE_H492.py
  .venv_post/bin/python POST_H492.py
POST_H492.py invokes the existing Choi-only comparison. It prints H492 setup
times, first outer/first PCD wall-clock timestamps and old/new summaries.
The old H491 run did not report the same wall-clock startup window, so no
exact speedup is asserted from unequal timing windows. Compare end-to-end time
and matched residual/physics results; native PCD setup takes place at first solve.

Validation here: reconstructed H491/H492 drivers compiled with g++; all five host
backends compiled. On a 192-hex, uniform-inlet square U-bend (not the actual
43k Choi or the user's mapped profile), initial solution, k, tau, nut, wall
state and normalization vectors were bitwise equal in text checkpoints.
First outer residuals identical: mom 1.06340347033, cont 1.40475777829,
k .0316789000787, w .0563298756995. First PCD FGMRES: 4 iterations, drop
.065618218166717063, identical before/after and relaxed residuals.
Both variants then failed the same H471B scalar positive-diagonal check on the
coarse test. Full CUDA and Choi convergence remain to be verified on workstation.
