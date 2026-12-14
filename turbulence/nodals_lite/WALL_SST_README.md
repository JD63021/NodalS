# Invariant wall-SST integration

This is an opt-in source integration into the **same NodalS-lite checkout**, based on published commit `7ea2a8e2b5af7a7829978510bf3111b03ff40944`. Existing `run_general.py` cases keep their legacy behavior unless they request adaptive sampling or explicitly select `ktau_sst` / `komega_sst`. The published `src/` tree, CPU solver, old restart behavior, and selectable legacy formulation modes are not overwritten.

The imported native paths deliberately retain separate ABI-compatible copies of the validated invariant kernels. The published formulation-switchable `Params` structure and the earlier invariant A4/A12 `Params` structure are not interchangeable. Do not load the imported RANS libraries through the published `Native` class. The wrapper dispatches in a fresh Python process to prevent stale uploaded wall state between cases. A future consolidation can remove duplication after numerical parity is established.

## Editable case keys

- `turbulence_model`: `ktau_sst` (reciprocal omega) or `komega_sst` (direct omega).
- `wall_sampling`: `centroid` (native original centroid law) or `adaptive` (A7 cached A4 line/point sampler).
- `adaptive_spalding_min_yplus`: 30; `adaptive_spalding_max_yplus`: 300.
- `adaptive_tau_yplus`: 300 by default. This is the wall-omega reconstruction sampling target for **both** scalar formulations; the Sudo validated case used 50. No runner override.
- `adaptive_ray_max_m`, `adaptive_geometry_refresh`, `adaptive_threads`: editable; preserve the tested geometry-dependent ray limit.
- `inlet_tau` and `inlet_omega` are reciprocal, if both are supplied. Direct omega checkpoints contain both `omega` and reciprocal `tau` for compatibility.

The adaptive path preserves twelve-point line sampling, ray tracing/fallback hierarchy, geometry refresh, native state upload and physical/slip face policies. It preserves direct and reaction force recovery independently. The new optional centroid route uses the native centroid state before any adaptive state upload. Saved wall arrays use the historical field names `adaptive_wall_states` and `adaptive_sampling` for both modes; the explicit `wall_sampling` metadata distinguishes the two. Legacy non-opt-in centroid behavior is untouched.

## Build and run

Run from `turbulence/nodals_lite`:

```sh
xdg-open cases/ahmed25_wall_sst.case
CUDA_VISIBLE_DEVICES=0 bash RUN_WALL_SST.sh cases/ahmed25_wall_sst.case
bash RUN_WALL_SST_MONITOR.sh cases/ahmed25_wall_sst.case
python POST_WALL_SST.py cases/ahmed25_wall_sst.case
```

The example case requires an existing A6 Ahmed mesh at `meshes/a6_ahmed25.npz`; no meshes are distributed. Prefer importing your exact verified case with `IMPORT_WALL_SST_CASE.py` rather than changing solver controls. Outputs use fresh timestamped directories. `POST_WALL_SST.py` selects the newest saved checkpoint, reports native flow/quarter diagnostics and runs Ahmed axle recovery if appropriate. `--force-breakdown` additionally recovers body-surface forces. Geometry-specific Sudo total-pressure and full straight-pipe postprocessing scripts remain in their original validation kits; the generic postprocessor does not claim to reproduce their full diagnostics.

Builds are stored under `wall_sst/build`, not the original build directory. The new modules use the published source includes `src/pmis_session.inc` and `vendor/nodals_amg/hybrid_cf_overload.inc`, already tracked in the repository. Use `CUDA_ARCH`, `NVCC`, `CXX` for toolchain configuration. Actual CUDA build, A12 CPU/GPU scalar parity audit and native sampler parity run during the first applicable production launch. Host samplers are reused on subsequent runs. The integrated production path is GPU-only, invariant Bazilevs/symmetric degree-six, BF3/full32, and fresh-start only for now. Existing CPU, legacy formulation, split-wall and restart routes are retained separately. No new turbulence line integration is introduced.

## Provenance and test status

Native A4 sources: user-supplied `NODALS_A12_SOURCE_INPUT.tar.gz`, invariant/src_a4_adaptive. Native A12 sources: `NODALS_A12_INVARIANT_OMEGA.tar.gz`, src_a9_omega. Native C++ source trees and sampler C++ sources are byte-identical to those archives. Python integration changes: public case routing, explicit editable settings, optional native centroid path, optional Ahmed body diagnostic for non-body meshes, resolved output paths, build isolation and direct-force error keys. The experimental pipe and Sudo drivers themselves were not present in the inspected A12 archives, so end-to-end parity with those drivers must be checked using their original meshes and cases. No claim of new validation results.

Preparation checks passed: Python compilation, A4 sampler and fallback audit, A7 cache parity audit, A12 invariant 48-permutation assembly audit, synthetic native centroid/adaptive state hook tests in both variants, and explicit target 50/300 test showing identical momentum state but changed turbulence boundary omega. Full CUDA run has not been performed in the preparation environment. Run the known 613k Ahmed case before committing; compare direct coefficients and axle lift to the saved A15 reference (iteration 700 direct CD 0.3070574, CL 0.3510397). A full straight-pipe regression should follow. Do not commit builds, meshes, checkpoints, VTU or generated results.

## Ahmed 25-degree integration regression — 2026-12-14

613056 tetrahedra, 121544 nodes.
Direct k-omega SST, invariant Bazilevs stabilization,
symmetric degree-six BF3 quadrature.

Adaptive Spalding sampling: y+ 30–300.
Turbulence sampling target: y+ 300.

Iteration 500:

| Coefficient | Original A15 | Integrated |
|---|---:|---:|
| CD | 0.306802 | 0.306788 |
| CL | 0.350733 | 0.350785 |
| CL_front | 0.007929 | 0.007907 |
| CL_rear | 0.342804 | 0.342878 |

Mean production time: 1.0304 s/iteration on RTX 3060.

Result: PASS — numerical reproduction of A15.
The adaptive sampling reporting bug was corrected in both runners.
Full production regression of the integrated k-tau and centroid
options remains pending.

The portable 613k case requires meshes/a8_a5_bulk.npz,
which is not distributed with the source.
