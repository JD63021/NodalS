# T8B native thermal assembly and staggered thermal update

Requires T1–T8 installed on experimental/nodals-lite-thermal-gpu, based on ec88f3a.
The previous T8 GPU solve passed on the actual SST field. This additive kit retains all reference solvers. No momentum source is overwritten. `run_cht_t8b.py` applies an opt-in, exact-anchor in-memory overlay to `wall_sst/run_a4_adaptive.py`. It fails visibly if the A4 source has changed. It is intended only for the centroid k-tau SST pipe. The production loop path is not exercised in the build environment (no CUDA or actual SST fields).

Run `python PREPARE_CHT_T8B.py` once to create editable cases using the actual local T3 and T8 cases. The frozen mode uses the explicitly chosen checkpoint; the staggered mode starts from the existing SST initial mesh and updates temperature once each outer cycle. No restart capability is added to A4. No changes to legacy SST cases. All four inner flow settings are 0.1; existing coupled momentum predictor still uses its configured GS sweep count. Thermal correction solves `A delta = b - A theta_old`; the scaled inner relative residual is relative to the correction RHS. Original unscaled global residual, energy conservation and LU error are separate acceptance diagnostics. No LU fallback; optional final LU is independent verification.

Native fluid kernel: conservative convection, variable effective diffusivity, invariant SUPG strong residual, original four-point bulk (degree 2) / symmetric degree-6 BF3 quadrature, outlet face integral. Native solid kernel: exact P1 diffusion/source. Native interface kernel: (S-F)^T H(S-C). CSR scatter uses static host slot maps, native atomics; solid assembled once; graph, RCM, coloring cached. Geometry and wall-law coefficient evaluation are host-side; CSR values return to host for reduction, scaling, correction RHS, and then are uploaded to GPU solver. No claim of fully device-resident assembly/solve pipeline. The wall state uses the current diagnostic wall states on report/final steps; otherwise lags one iteration. Final fixed-step matrix audit uses current flow wall snapshot.

CPU verification on 69,120 fluid and 92,160 solid tets with synthetic BF3-active turbulent field: fluid matrix 2.038e-16, solid 1.883e-16, interface 0, combined 1.884e-16, RHS 0 relative errors. Nine frozen updates with scaled rtol 0.1: global residual 1.341e-10; LU max error 9.582e-10 K; 12 colors. Synthetic Nu 85.04 is not a DNS comparison. CUDA compilation and coupled SST run remain to be tested on workstation.

Run integrated: `CUDA_VISIBLE_DEVICES=0 bash RUN_CHT_T8B.sh cases/t8b_pipe50_ktau_cht.case`.
Run frozen: `CUDA_VISIBLE_DEVICES=0 bash RUN_CHT_T8B.sh cases/thermal_T8B_frozen.case --frozen`.
Post: `python POST_CHT_T8B.py <case>`.
