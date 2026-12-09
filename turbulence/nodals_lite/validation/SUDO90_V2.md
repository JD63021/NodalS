# Sudo90 v2 validation — 2026-12-09

Source: user-provided POST_SUDO_S3_FULL.sh report for
`sudo90_s3_full_20261209_182630_1816944`, iteration 400. This is a curated
summary, not a raw log or a GPU rerun performed in the packaging environment.

Mesh: 455030 tetrahedra, 88302 nodes, one RTX 3060. From the original
iteration-zero potential field; 400 fixed outer iterations. All accepted
optimizations enabled, graddiv/supg/pspg=1, vms_cross_stress=0,
vms_residual_stress=0, bf3_precision=full32, wall_profile=split,
scalar_reconstruction=direct, scalar_execution=split, nut_projection=dedicated,
pressure_cache_p1/p2=true, amg_rebuild_every=10, amg_refresh_fine=false.

| Last 50 outer iterations | Mean (ms) |
|---|---:|
| Production | 474.5161145 |
| Separate diagnostic reassembly | 228.0155454 |
| Momentum assembly | 198.127 |
| Interior kernel | 80.969 |
| BF3 volume | 62.516 |
| FP64 wall state | 2.478 |
| FP64 wall traction | 5.707 |
| BC preparation | 9.713 |
| Nodal block stage | 8.636 |
| Schur construction | 54.059 |
| Schur and BC total | 72.541 |
| AMG setup | 18.972 |
| Native SIMPLE total (includes AMG) | 80.304 |
| SIMPLE iterations | 29.894 |
| k assembly | 21.800 |
| tau assembly | 21.900 |
| Combined scalar assembly | 43.709 |
| Scalar solves | 22.401 |
| Viscosity projection | 21.198 |

Nested timings are not additive. Production time excludes separate diagnostics.
45 reuse iterations mean 456.575948 ms; 5 rebuild iterations mean 635.977614 ms.
Peak tracked GPU memory 530.02202 MB, 1164.80676 MB per million tets; retained
host pressure cache 193.38932 MB. Not total VRAM or a multi-size memory test.

At iteration 400: dP=27.309607836983332, wall shear=0.22498134264971165,
Cf=0.005996573283657208, y+=52.906910274857694, flux error=-5.296e-6 percent,
absolute momentum residual=5.584e-6, continuity residual=1.444e-8.
BF3 physical divergence RMS=19.9814291 1/s, mean absolute=9.38281101 1/s,
maximum sampled=1901.79960 1/s, P1-only RMS=12.7186289 1/s.
Bend-exit intensity=0.049111211, beta matched=0.213207, beta dense=0.202723,
normalized RMSE vs Sudo=0.0363127. Pressure misses=0, scalar misses=143.
P1 builds/hits=5/1995; P2=1/399; AMG builds=40, expected schedule matches.

## Packaging checks

Clean CPU build and audits passed: split wall A relative difference
1.084e-16 (other matrix/RHS/wall-state differences zero); pressure cache
bitwise agreement for changing coefficients, graph-change rejection;
S3 audit 864 element states with zero scalar matrix/RHS/projection difference.
The two-cycle 960-tet CPU regression had maximum relative field difference
1.596e-9 and matching linear iteration counts. Native CPU compilation emitted
inherited GCC buffer-copy bounds warnings; these require separate investigation.
CUDA compilation was not repeated in the packaging environment. The GPU
validation figures above are from the user's actual workstation run.
