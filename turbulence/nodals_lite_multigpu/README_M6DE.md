# M6DE — persistent flow assembly, compact segregation, affine P1 fast path

Based on M6PMIS with the original pinned NodalS PMIS backend. No changes to its hierarchy or pressure PCG. The four-point interior quadrature and generic BF3 wall treatment are retained.

## Options (orthogonal, old defaults retained)

* `--fast-interior`: specialized affine P1 momentum volume kernel, four quadrature states prepared in parallel on CUDA, closed-form gradient contractions. Uses one 16-entry local nodal scatter map (derived within each cell) for all five CSR operators; no global scatter map. Does not change quadrature or governing equations. For high/full quadrature the generic volume integration remains in use, with the same scatter optimization.
* `--compact-walls`: allocate and transfer wall states only for tagged wall faces. Advanced assembly (any option above/below) enables this automatically.
* `--persistent-flow`: retains momentum assembly geometry, graph, numerical buffers and scratch across nonlinear cycles. Updates input fields, zeros output values and copies assembled values back for the existing host boundary-elimination/SIMPLE ABI. This intentionally overlaps retained assembly allocations with transient SIMPLE and scalar work; no claim of completely GPU-resident fields or elimination of transfers.
* `--compact-segregated`: only affects segregated mode. Stores three diagonal component matrices, not nine dynamic blocks. Nonlinear cross terms are contracted directly against the velocity at the start of the outer iteration, not assembled globally. The static molecular cross operator is constructed once using three component-row passes (never all nine blocks simultaneously on the device) and retained on the **host**; its action is added to the explicit source each cycle. Full 3x3 nodal blocks, including cross terms, are accumulated separately for block Schur. Cross sources are lagged for the four scalar momentum GS sweeps; the numerical iteration is deliberately different from the original sequential component GS. It supports single-cycle SIMPLE and optimized assembly only. For nested SIMPLE use the original full storage coupled/segregated options. For the final nonlinear residual a fresh assembly evaluates the cross action at the final state, so the full residual is recovered; intermediate frozen SIMPLE momentum residual in compact mode is the residual of the lagged predictor system.

## Build and benchmark

`bash BUILD.sh gpu` imports the original pinned upstream AMG and automatically runs all operator tests, including M6DE. CPU-only environment available during development; CUDA compilation and timings require the target GPU.

All benchmark runs use full SST k-tau equations, wall functions, viscosity update, fixed **two** nonlinear iterations and one SIMPLE correction per iteration. No early stopping based on residuals. Final diagnostic reassembly is not a third SIMPLE cycle. `total_loop_s` includes final diagnostic reassembly; per-cycle production times exclude it. Initial turbulent-viscosity projection is before the loop; cumulative scalar phase timings include it. Peak native bytes sum overlapping retained flow, native solve/scalar/Schur buffers and PMIS allocations. They exclude CUDA runtime, driver and untracked memory. Per-cycle peak excludes diagnostic reassembly; phase and overall peaks include it. Host RSS reported separately.

Recommended serial comparison on unchanged mesh sizes:

```
python SCALE.py --backend gpu --mode both --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --fast-interior --compact-walls
python POST_SCALE.py
python SCALE.py --backend gpu --mode both --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --fast-interior --persistent-flow
python POST_SCALE.py
python SCALE.py --backend gpu --mode segregated --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --fast-interior --persistent-flow --compact-segregated
python POST_SCALE.py
```

`POST_SCALE.py scaling/<timestamp>` can revisit any benchmark. The new report includes allocation, upload/zero, kernel and download timings and retained flow bytes. `--mode both` with `--compact-segregated` compares full coupled and compact segregated in one invocation.

Editable full nonlinear cases: `cases/rotated_coupled_single_cycle_m6de.case`, `cases/rotated_segregated_single_cycle_m6de.case`. All original cases preserved. Do not use the full nonlinear cases for timing experiments; `SCALE.py` fixes work at two cycles.

## Verification

CPU build and operator tests passed. Two tetrahedra (one with two wall faces) with nonuniform velocity, viscosity and k; two updates exercise persistent buffers. Max relative operator difference < 2e-16, compact explicit RHS and full momentum residual at assembly state < 2.4e-16; three diagonal blocks and exact full nodal blocks verified. Two-cycle rotated SST pilot on 960 and 7680 tetrahedra finished with finite fields. At 7680 tets legacy CPU AMG hit its 20 PCG cap; no turbulence solver misses. GPU PMIS convergence and converged RANS physical accuracy for compact cross lagging remain unverified. No 8M mesh test performed.
