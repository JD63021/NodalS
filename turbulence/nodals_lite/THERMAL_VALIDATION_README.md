# NodalS-lite thermal development baseline

Verified on 2026-12-14.

## Laminar momentum

P1/P1 tetrahedral FEM, invariant Bazilevs stabilization,
strong no-slip, BF3 disabled, turbulence disabled.

L03 optimized GPU solver:
- Re = 200
- 69120 tetrahedra, 13689 nodes
- Whole pressure drop error: -0.906%
- Developed pressure slope error: -0.363%
- Velocity profile L2 error: 1.349%
- Mean cycle time: 0.0615 s
- Converged in 81 iterations
- Fast P1 matrix parity: machine precision
- P1/P2 pressure caches enabled

## Thermal validation

| Test | Reference Nu | Computed Nu | Error |
|---|---:|---:|---:|
| T1 Laminar CHF | 4.363636 | 4.362613 | -0.0235% |
| T2 Laminar CWT | 3.656793 | 3.667692 | +0.2980% |
| T3 Turbulent CHF | 116.6 | 114.129492 | -2.1188% |
| T4 Turbulent CWT | 114.8 | 112.258673 | -2.2137% |
| T6A Analytical CHT | 4.363636 | 4.365470 | +0.0420% |
| T6B Physical CHT | 4.363636 | 4.328400 | -0.8075% |
| T7 Turbulent CHT | 116.6* | 114.164685 | -2.0886% |

* CHF DNS is a comparison, not an exact CHT reference.

Turbulent benchmark:
- Re = 44001
- k-tau SST
- Centroid Spalding sampling
- Mean y+ = 45.656
- Pr = 1, Prt = 0.85
- BF3 reconstructed velocity in thermal transport
- Jayatilleke thermal wall treatment
- Momentum physical quantities stabilized
- Formal momentum stopping criterion not satisfied

## T5 solid conduction

All eight coarse/fine tests passed.

Observed L2 convergence orders:
- Heated slab: 2.000
- Heated cylinder: 1.959
- Composite cylinder: 1.998

Nominal aluminum and stainless steel material properties.
Element-wise conductivity and volumetric heat generation.

## T6 laminar CHT

Shared interface temperature DOFs.
Monolithic dimensional thermal matrix.

- Fluid L2 convergence order: 2.007
- Solid L2 convergence order: 2.020
- Fluid tetrahedra: 69120
- Solid tetrahedra: 92160
- Global temperature DOFs: 29241

## T7 turbulent CHT

Separate coincident fluid and solid interface DOFs.
Implicit centroid thermal resistance coupling.

Interface matrix:
K = (S-F)^T H (S-C)

- Fluid tetrahedra: 69120
- Solid tetrahedra: 92160
- Global temperature DOFs: 33129
- Generated heat: 137.713643 W
- Transferred heat: 137.713643 W
- Global discrete energy error: -1.97e-11%
- T4 temperature parity: 9.62e-16
- Interface flux replay error: 1.74e-16
- Assembly: 0.446 s
- CPU sparse LU: 1.421 s
- Total: 2.434 s

## Limitations

Steady, constant-property, one-way coupled thermal transport.
No buoyancy or temperature feedback into momentum.
Structured pipe CHT shell generator.
Conforming material interfaces.
Direct P1 gradient flux recovery is less accurate than
reaction-based recovery.
Turbulent thermal validation is limited to one Re and Pr.
Thermal CPU sparse LU is the verified reference path.

## Reproducing benchmarks

Generate meshes locally:

    python laminar_mesh.py meshes/laminar_pipe50_sym_8k.npz --nr 3 --nz 40
    python laminar_mesh.py meshes/laminar_pipe50_sym_69k.npz --nr 6 --nz 80

Run the L03 laminar case.
Run PREPARE_T3_FLOW.py to generate the turbulent pipe mesh.
Use cases/t3_pipe50_ktau.case for the turbulent reference.

Some thermal cases contain historical result-directory names.
Update flow_run to the newly generated local checkpoint directory
when reproducing these calculations on another machine.

Generated meshes, results and compiled libraries are not included.

## Next development: T8

Generalized native CPU/CUDA thermal assembly.
Matrix and RHS parity against T1-T7.
GPU iterative solution and preconditioning.
Static solid matrix caching.
Memory and performance verification.

Retain the current Python/SciPy implementation as an independent
numerical reference throughout T8.
