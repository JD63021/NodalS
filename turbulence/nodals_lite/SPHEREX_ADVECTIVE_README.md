# Spherex CHT: advective thermal transport

Benchmark completed: 2026-12-15

## Geometry

Hot fluid: 1,204,660 tetrahedra, 308,533 nodes.
Cold fluid: 1,058,587 tetrahedra, 273,814 nodes.
Solid: 1,276,668 tetrahedra, 434,117 nodes.

Total: 3,539,915 tetrahedra.
Temperature DOFs: 1,016,464.

## Physical model

Re = 10000 in both fluid regions.
Hot inlet = 400 K.
Cold inlet = 300 K.
Pr = 1.0.
Prt = 0.85.
Solid conductivity = 15 W/m/K.
Insulated exterior.
No volumetric heat generation.

## Frozen momentum solutions

P1P1 stabilized FEM, BF3 wall correction.
Invariant Bazilevs stabilization.
Symmetric degree-six wall quadrature.
Reciprocal-tau SST.
Centroid wall sampling.

Hot: iteration 1500.
Cold: iteration 1000.

| Quantity | NodalS | OpenFOAM 12 |
|---|---:|---:|
| Hot pressure drop Pa | 915.454 | 921.377 |
| Cold pressure drop Pa | 830.858 | 918.681 |

## Thermal convection comparison

All three calculations use identical frozen momentum fields,
thermal diffusion, interface coupling and wall treatment.

| Quantity | Conservative | Skew | Advective |
|---|---:|---:|---:|
| Mean interface duty W | 153.403470 | 151.538817 | 150.225805 |
| Hot outlet K | 353.070214 | 351.674923 | 352.737251 |
| Cold outlet K | 347.045099 | 346.356643 | 346.424760 |
| Maximum hot T K | 687.674728 | 499.379438 | 405.479367 |
| Maximum cold T K | 437.903027 | 381.447463 | 365.036783 |
| Maximum solid T K | 409.500276 | 402.884473 | 399.589009 |
| Hot nodes above 410 K | 19660 | 4654 | 0 |
| Solid nodes above 400 K | 12146 | 3666 | 0 |
| Signed energy imbalance with reactions % | 0.000213 | -4.245975 | -1.608749 |
| Thermal residual | 4.652e-8 | 2.400e-8 | 2.138e-8 |
| Thermal time s | 36.388 | 37.855 | 38.791 |

OpenFOAM reference interface duty: 155.501 W.
Advective interface duty difference: -3.39%.

## Advective implementation

Galerkin convection:
    Ni * (u dot grad Nj)

SUPG strong residual:
    u dot grad Nj - grad(alpha_eff) dot grad Nj

No explicit conservative convection port matrices.
Port matrices are retained for independent energy diagnostics.

BF3 velocity enrichment is retained.

The original conservative thermal implementation is unchanged.

## Main findings

The conservative thermal formulation produced severe
temperature overshoots with the weakly divergence-free
discrete velocity field.

The original maximum hot temperature was 687.675 K.
Advective convection reduced it to 405.479 K without
remeshing or changing the momentum fields.

Original hotspot node 6310:
    Conservative: 687.675 K
    Skew:         498.306 K
    Advective:    394.448 K

The advective operator preserves a constant field to
machine precision: normalized row defect = 1.802e-16.

The solid temperature remains within 300-400 K.

Advective convection is the preferred provisional CHT
formulation for this benchmark.

## Known limitations

The advective formulation is not strictly conservative
for a discretely non-divergence-free velocity field.

Global energy imbalance including inlet reactions:
    -1.608749 percent.

Column balance defect:
    2.416823 W.

The algebraic solver passed.
The original strict thermal energy acceptance criterion
did not pass.

Mild hot-side overshoot of 5.479 K remains.
No experimental Spherex validation was performed.
Full matrix parity and full LU checks were not performed
for this large case.

## Performance

Thermal matrix: 18,922,103 nonzeros.
17 multicolor Gauss-Seidel colors.
Tracked native thermal memory: 309.56 MiB.
Thermal solve workflow: 38.79 seconds.

RTX 3060, CUDA 12.2, sm_86.

## Preferred source files

THERMAL_SPHEREX_ADVECTIVE.py
thermal_native/thermal_assemble_advective.cpp
thermal_native/build_assembly_advective.sh
cases/spherex_T10B_advective.case

The skew-symmetric experiment is not recommended as
the baseline for further thermal development.
