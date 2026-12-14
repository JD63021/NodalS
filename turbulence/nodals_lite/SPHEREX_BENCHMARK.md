# Spherex CHT benchmark — December 14, 2026

## NodalS configuration

- P1 FEM with BF3 velocity reconstruction.
- Invariant stabilization and k-tau SST.
- Centroid Spalding momentum wall treatment.
- Jayatilleke thermal wall treatment.
- Conservative scalar transport with SUPG.
- Native GPU thermal assembly.
- Monolithic three-region temperature system.
- Independent asynchronous momentum solutions on two RTX 3060 GPUs.
- Hot inlet 400 K; cold inlet 300 K.
- Inlet Reynolds number 10000.

## Mesh

Hot fluid:  1204660 tetrahedra
Cold fluid: 1058587 tetrahedra
Solid:      1276668 tetrahedra
Total:      3539915 tetrahedra

Temperature DOFs: 1016464
Thermal matrix nonzeros: 18922103

Both fluid-solid interfaces are conforming.

## Cross-solver comparison

OpenFOAM Foundation 12 uses polyhedral dual meshes,
k-omega SST, bounded upwind convection, and 16 MPI ranks.

| Quantity | NodalS | OpenFOAM |
|---|---:|---:|
| Hot pressure drop (Pa) | 772.467 | 921.377 |
| Cold pressure drop (Pa) | 805.311 | 918.681 |
| Hot outlet temperature (K) | 353.183 | 352.731 |
| Cold outlet temperature (K) | 346.958 | 348.332 |
| Hot-to-solid heat duty (W) | 153.040 | 156.371 |
| Solid-to-cold heat duty (W) | 153.040 | 154.631 |
| Mean wall heat duty (W) | 153.040 | 155.501 |
| Wall-duty-based effectiveness (%) | 47.03 | 47.79 |

NodalS frozen momentum checkpoints: hot 300, cold 100.
OpenFOAM iteration: 600.

Mean wall heat duty differs by approximately 1.58%.

## Thermal performance

Native thermal assembly: approximately 0.265 seconds.
Complete thermal calculation: 37.35 seconds.
Thermal corrections: 7.
BiCGStab iterations: 545.
Final relative residual: 1.9617e-8.
Solid energy imbalance: 0.000144 percent.

## Momentum performance

Hot GPU: approximately 3.30 seconds per outer iteration.
Cold GPU: approximately 7.27 seconds per outer iteration.

GPU 0: PCIe Gen4 x16.
GPU 1: PCIe Gen3 x1.

OpenFOAM complete CHT: approximately 300 seconds
for 600 iterations on 16 CPU cores.

## Limitations and future work

- This is cross-solver agreement, not experimental validation.
- NodalS momentum fields were not fully converged.
- Adaptive momentum wall sampling remains to be compared.
- Local temperature overshoots require further investigation.
- Fluid wall-node temperatures are not directly equivalent to
  physical wall temperatures in the centroid wall formulation.
- Full-size thermal matrix parity and sparse LU were not checked.
- Momentum GPU residency and PCIe transfers require optimization.
- Retain the existing conservative SUPG thermal formulation.
- Performance comparisons are not at matched numerical accuracy.

The externally obtained CAD files, generated meshes,
checkpoints and simulation results are not included.
