# G4D1: scalar assembly-to-BiCGStab bridge

G4C2 is retained via `g4d1=false` (the default for existing cases). G4D1 preserves the FP64 scalar BiCGStab with diagonal (Jacobi) preconditioning, initial-residual normalization, true residual check and continuation on tolerance miss. Default scalar_rtol=0.01, scalar_maxiter=150. No MCGS, FGMRES, or FGS is added in this milestone.

`rans_scalar_g4d1` calls the same scalar assembly, retains the full device CSR and RHS, streams static diffusion in bounded 2 MiB chunks, uses cached host symbolic reduction plans to restrict CSR and form the boundary-adjusted RHS, extracts/checks the positive diagonal and releases full matrix storage before allocating BiCGStab vectors. The existing BiCGStab iteration is shared by both paths. No dynamic scalar CSR values are transferred across PCIe in the normal G4D1 path. Static coefficients, graph, geometry, free map, BC and fields are still uploaded per call. Candidate k/tau fields are downloaded; clipping, relaxation, wall tau and nut projection remain in the original host-managed loop. Dot/norm scalar reductions remain host-controlled. The initial static scalar assembly is unchanged. No claim of full residency across nonlinear cycles.

Build: `bash BUILD.sh gpu` (bundled pinned PMIS source). CPU build and all nine inherited tests passed here; actual CUDA compilation and execution are unverified. Full two-cycle CPU audited comparisons at 960 and 7680 tets with legacy AMG passed bitwise field parity, matching iteration/limiter counts, unchanged tracked peaks 0.962512 and 7.388656 MB. Eight frozen operator audits gave zero matrix and RHS relative differences, maximum absolute true residual ratio difference 6.94e-18. Both CPU runs had two pressure misses at 7680 tets. CPU 960-tet non-audited comparison at scalar rtol=0.1 also passed. See evidence/G4D1_CPU*.txt.

Run matched comparisons (both paths use G4C2 momentum and identical scalar tolerances):
```
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4D1_COMPARE.py --rings 2 4 --audit
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4D1_COMPARE.py --rings 8 16
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4D1_COMPARE.py --rings 20 25
python POST_SCALE.py
```
Optional looser BiCGStab tolerance: add `--scalar-rtol 0.1` to matched comparison (not FGMRES/FGS). `--scalar-maxiter` is editable too. Comparing different tolerances only estimates per-cycle cost, not converged accuracy. Field/count REVIEW exits nonzero but preserves logs; large mesh scalar BiCGStab sensitivity was already present in G4C2. Audit uses the same frozen full and reduced matrix and boundary RHS, plus independent host true residual calculation; audit transfers matrices deliberately. Timing excludes audit where possible; g4d1_total includes the native audit copies. `g4d1_explicit_h2d_bytes/d2h_bytes` covers the fused scalar call's explicit payload only, not initial static setup or individual dot/norm reductions. `g4d1_bulk_matrix_d2h_bytes` counts audit matrix copies; `g4d1_bulk_dynamic_matrix_h2d_bytes` excludes immutable diffusion and graph inputs. `scalar_assembly` includes fused restriction and static addition; `scalar_solve` includes solution copy. `g4d1_total` is the full native call and overlaps those counters.

Editable case `cases/g4d1_rotated.case`; set `audit_g4d1=false` for production timing. Run `bash RUN.sh cases/g4d1_rotated.case`; `python POST.py`.
