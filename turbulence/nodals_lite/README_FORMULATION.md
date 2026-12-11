# NodalS-Lite runtime formulation controls

Scope: single-GPU `NodalS-lite` P1/P1 + BF3, `run_general.py`, `run_sudo_production.py`, and `run_sudo_s3_production.py`. The separate experimental adaptive, k-omega, and multi-GPU source trees are not migrated. This does not change the mesh, wall sampling, BF3 constraints, Schur complement, momentum solver, pressure AMG, SST equations, or case iteration tolerances.

Add these independent keys to an editable JSON `.case`. Missing keys default to the listed invariant configuration, and resolved values are printed and stored in `case.json`.

```json
{
  "stabilization_metric": "invariant",
  "stabilization_model": "bazilevs",
  "wall_quadrature": "symmetric_degree6"
}
```

For exact legacy assembly select `legacy_jacobian`, `bazilevs`, and `legacy_duffy`. For the alternative stabilization select `algebraic` with either metric and quadrature. The choice is at startup, not hot-swapping during a run. No new compilation per combination. `graddiv`, `supg`, and `pspg` remain unchanged multipliers. `optimized_quadrature` and precision/assembly variants remain separate existing options.

- Metric invariant: G = 3/4 sum_i grad(N_i) grad(N_i)^T; g2 = 1/4 sum_i |grad(N_i)|^2. Legacy: G excludes anchor zero, g2 = |grad(N_0)|^2.
- Let a=sqrt(u^T G u), d=6 nu_eff sqrt(G:G). Bazilevs tau_M = 1/sqrt(a^2+d^2). Algebraic additive tau_M = 1/(a+d). tau_C = 1/(tau_M*g2) in both. Scalar stabilization has reaction R: sqrt(a^2+d_s^2+R^2) vs a+d_s+abs(R). This is a newly specified alternative; not a residual-bubble inverse or a validated old algebraic model.
- Symmetric degree-six: 24 positive points, padded with zero-weight centroid slots to 27/36 so storage and packed offsets stay unchanged. Legacy Duffy: original 27 dynamic and 36 static points. Four-point optimized interior rule unchanged. Wall-distance sample locations follow the selected rule, also in dedicated nut projection, packed/dense layouts and serial reference. Analytical polynomial moment variants retain their original exact-moment behavior.
- ABI: added an int formulation in Params' former alignment padding. Rebuild native RANS and distance libraries; Python explicitly checks the RANS ABI marker and distance uses new suffixed symbols. A library from an old build is not safe to use with the patched Python interface. Existing SIMPLE/AMG/host CSR libraries can be reused.
- Old checkpoints may be used with explicit legacy options for exact historical continuation, or intentionally with different formulation choices. Runners warn if the checkpoint lacks formulation metadata or records a different formulation. No additional restart lock. New checkpoints record formulation settings where checkpoint support exists.

## Build once per existing native precision/optimization variant

`bash BUILD_FORMULATION_LIBS.sh gpu full32_wall_split` builds current S3 CPU/CUDA RANS libraries and wall distance. Select `full32_direct`, `full32`, `stabilized`, `fp32`, `lowrank`, or `analytic` as needed, optionally several in one invocation. It does not rebuild the unchanged SIMPLE, AMG or host CSR libraries. Use the original build scripts if those are missing; then rebuild the patched RANS/distance libraries. `CUDA_ARCH` defaults to `sm_86`; `NVCC` and `CXX` can override compiler paths. Do not reuse old RANS/distance binaries via the existing optional prebuilt-library copy routes.

## Test evidence and limitations

Preparation tests on the Dec 10 archived single-GPU source, not a checkout of the exact online head: full32 and FP64 lowrank element audits for all eight combinations (72 positive vertex permutations per combination across six thickness ratios down to 1e-6), optimized bulk vs generic, original legacy vs migrated legacy element streams bit-identical, scalar baseline/direct and dedicated eddy-viscosity projection over 1536 states, wall-distance packed/dense/serial reference against exact plane distances. CPU native libraries compiled. The relevant source hooks and production-runner patterns were checked against online NodalS-lite files. The installation script reruns the audits against the actual user's checkout, including old vs new assembly. CUDA compilation and full nonlinear runs on the exact online checkout remain unverified. Existing compiler warnings in unrelated buffer-copy code were observed. No performance claim for the new runtime switch or RANS accuracy claim for the algebraic model. The independent experimental Ahmed force reconstruction scripts must be updated before interpreting stabilization-reaction forces for arbitrary knob choices; do not use hardcoded invariant or legacy force reconstruction for another formulation. No Git mutation performed by installer or build script.
