# G4C1: device-local inverse -> Schur -> PMIS refresh -> SIMPLE

This is a **partial G4C milestone**, not a fully resident momentum/RANS solver.
G4B remains unchanged as reference (`g4c_schur=false` by default). Pinned PMIS vendor dependency is included.

## Change
- In the GPU PMIS production path, upload reduced A/B/D/G/C/Bt, raw free-node H and S graph through the existing native SIMPLE boundary. No inverse or numerical S upload. Compute raw inverse and symmetric Q in the final solver inverse buffer (H overwritten), initialize S using C slots, then form S=C+B Q B^T directly from B's horizontal CSR rows. Reuse B already allocated by SIMPLE; avoid separate packed xyz value arrays in native workspace. Canonical row ordering matches the old Schur kernel. First host symbolic preparation validates identical three-component graphs via pack_xyz. The static B/Bt reduction is cached in G4B fused mode; host CSR graph remains fixed for one mesh/case. Device Schur scratch released before Krylov workspaces are allocated.
- FP64 S is consumed directly in PCG. Initial PMIS setup or configured rebuild downloads S once, then uses existing CPU hierarchy builder and GPU upload. Recurring PMIS refresh converts S values to FP32 and computes diagonal/L1 using FP64 accumulation then FP32 cast on device (preserves former host arithmetic). Fine refresh disabled if configured; coarse hierarchy remains frozen as before. Host graph check and small error flag remain.
- `audit_g4c=true` constructs the reference through old G4A/Schur path, compares both device inverse and S against it; on PMIS refresh also compares actual GPU fine values/diagonal/L1 against a CPU calculation from actual S. Audits cause additional matrix transfers, so disable for timings. Legacy CPU/AMG path still computes reference S to build/update the legacy hierarchy; not a residency claim for legacy.
- The full G4B assembly/BC -> Python -> native SIMPLE bridge, static coefficient streaming, host fields/residuals/wall values, scalar steps and diagnostics still remain. No unified RANS/SIMPLE owner yet. G4C2 should implement direct reduced device views and avoid full assembly/solver overlap, including moving frozen initial residual norms onto device. G4D handles turbulence residency. Static cross recomputation or storage must be separately measured.

## Run
```
cd "$HOME/Downloads/NODALS_G4C"
bash BUILD.sh gpu
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4C_COMPARE.py --rings 2 4 --audit
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4C_COMPARE.py --rings 8 16
python POST_SCALE.py
```
Compare G4B flow vs same flow + G4C1. `--variant native` optionally includes scalar BC bridge in both. Strict field/count comparisons retained (may require review due to variable scalar BiCGStab stopping). 2 full SST cycles, 1 SIMPLE correction each, not physical convergence. Larger meshes --rings 20 25 after checking small. Editable case `cases/g4c_rotated.case`. `g4c_schur=true`, `audit_g4c=false` for performance.

`g4c_hierarchy_s_d2h_bytes` should be nonzero on initial/rebuild cycle only. `g4c_prepare_d2h_bytes` includes scalar validation flags and optional audit copies; normal warm cycle should be 8 bytes (inverse and refresh flags with fine refresh enabled). `g4c_prepare_h2d_bytes` counts H, Schur maps and inverse status initialization, not all solver traffic. S graph, matrices, scalar solver traffic and existing AMG hierarchy upload are excluded from these new subcounters. `g4c_nodal_*`, `g4c_schur_*` are included in simple_device_setup; do not add them to total again. Native tracked peak excludes CUDA driver/context overhead. Compare full loop, warm cycle and actual memory, not host_schur_stage alone because work moved to native setup.

## Validation in development environment
CPU build produced all binaries and all 9 bundled operator-test scripts reported PASS. G4C_COMPARE.py --backend cpu --rings 2 4 --threads 1 --audit: both meshes exact field parity, same PCG/scalar counts and limiter counts. Four inverse/S audits returned 0 relative difference. CPU native peaks 0.962512 MB and 7.388656 MB, identical to G4B. 7680 CPU legacy pressure misses 2 in both paths. GPU compilation/execution and PMIS device-refresh audit not tested in development environment (no nvcc/GPU); GPU commands above are required. CPU wall-clock not used to infer GPU acceleration.
