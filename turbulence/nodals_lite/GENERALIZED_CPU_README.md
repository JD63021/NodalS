# Generalized single-region CPU integration (development)

Base: experimental/nodals-lite-cpu-omp. This branch preserves the original M3–M5 scripts and builds new libraries under build/generalized_cpu. The GPU generalized branch and thermal branch are separate; no incompatible native ABIs are mixed.

## New interfaces

- RUN_GENERALIZED_CPU.py: launches an isolated native CPU worker, editable JSON case, timestamped results, optional separate live monitor.
- RUN_GENERALIZED_CPU_FLOW.py: invariant k-tau SST, adaptive A7 state upload to M5 split-wall assembly, named port inputs, individual natural pressure outlet loads, generic wall force histories. Centroid guard on by default; cached physical target locations refreshed every 100 production cycles; wall states recalculated each cycle.
- RUN_GENERALIZED_CPU_LAMINAR.py: P1/P1 stabilized laminar SIMPLE, strong stationary no-slip (no BF3 or turbulence), independently prescribed inlet velocities and natural outlet pressure loads. At shared inlet/wall rim nodes, wall no-slip takes precedence. Inlet velocities in m/s; pressure_Pa in Pa; internal pressure is kinematic. Laminar forces are direct stress integrals, not BF3 reaction forces.
- generalized_cpu/named_mesh.py: import named linear tetrahedra and complete, disjoint triangular exterior patch groups. RANS wall types wall_function or slip; laminar wall type no_slip. Independent named inlets with k and omega (RANS) or velocity only (laminar). Outlet pressures are natural total-traction targets; the computed mean static pressure can differ due to normal viscous stress. Outlet reverse flow is reported; no dedicated backflow stabilization or turbulence boundary switching is implemented.
- Native pressure-shift audit compares G*1 on free velocity rows against an exact unit outlet traction and tests C*1. A mismatch stops the solver before use of nonzero outlet pressures.

## Coarse 50D RANS verification case

From a clean checkout:

```sh
cd turbulence/nodals_lite
bash BUILD_GENERALIZED_CPU.sh
python PREPARE_GENERALIZED_CPU_PIPE.py
xdg-open cases/generalized_cpu_pipe50_re10000_nr4_nz64.case
python -u RUN_GENERALIZED_CPU.py cases/generalized_cpu_pipe50_re10000_nr4_nz64.case
```

Independent monitor and postprocess:

```sh
python generalized_cpu/a9_live_monitor.py --case "$PWD/cases/generalized_cpu_pipe50_re10000_nr4_nz64.case"
python POST_GENERALIZED_CPU_PIPE.py
```

Requires GCC with OpenMP, Python, NumPy, SciPy, numba, pyamg, matplotlib (monitor); meshio is optional for Gmsh imports. No CUDA toolkit needed. Default threads=32, editable in the case. Generator preserves an existing editable case unless --force. The run requests convergence, not a fixed iteration count: max 1200 outer iterations, outer_rtol=1e-5, global_rtol=1e-2, pressure_rtol=1e-3, scalar_rtol=1e-2. An iteration-cap exit is not convergence.

Mesh: 24,576 tets, 5,265 nodes, 65 axial sections, 128 triangles per section; four named wall bands of 1,024 triangles each. Radial reflection connectivity is checked. D=0.0889 m, L=50D, nu=1.460735e-5 m²/s, rho=1 kg/m³, Re=10,000; Ub=1.6431214848 m/s. Smooth Colebrook Darcy factor=0.03088295035; reference pressure drop=0.5211204897 Pa per 12.5D, 2.0844819588 Pa whole. Plug inlet means the initial developing segment may depart from fully developed reference. The coarse mesh is not a mesh-independence result.

## Verification and limits

Local CPU component checks: 384-tet named mesh and slip mask, exact force integration, independent laminar boundary and direct force tests, independent unequal outlet-pressure P1 weak-form and direct stabilized Stokes solve. The reference solve had relative algebraic residual 3.835e-15, global mass imbalance 7.369e-15, common pressure shift velocity relative difference 1.780e-14. This reference is independent of the native nonlinear SIMPLE implementation. Compiled guarded A7 sampler: PASS, including unchanged legacy ABI and independent guards. Local pipe geometry reproduction confirms the values above.

Full native build: first GitHub Actions run 49463102180 passed compilation and guarded sampler; its nonlinear step stopped on missing inherited numba dependency before starting the solver. Dependency corrected in 10e3f22c468692b3a484fedc93daa7cca2f63406. See Actions for the subsequent run. Do not infer nonlinear convergence from component or short integration tests. Full 24k pipe convergence and native multiport nonlinear regression remain validation gates before LiteSolve integration.

Current scope: CPU k-tau and laminar; CPU k-omega and CHT not merged; Windows build and LiteSolve GUI not implemented. No claim of exact CPU/GPU parity for the new adaptive integration yet.
