# NodalS-Lite multicore CPU backend

Experimental OpenMP backend, retaining the existing CUDA implementation
and invariant P1/P1 + BF3 SST k-tau formulation.

## Development milestones

M1: Parallel momentum and BF3 wall assembly.
M2: Parallel SIMPLE, MCGS, nodal inverses, Schur, PCG and Galerkin products.
M3: Parallel turbulence assembly, BiCGStab and viscosity projection.
M4: Complete Re10M graded 50D pipe validation.
M5: Full AMG hierarchy reuse and selectable L1 Jacobi smoothing.

## Verification

Hardware: Ryzen 9 9950X3D, 16 cores / 32 threads.

M1: 73,728 tetrahedra.
Dynamic assembly speedup: 18.97x.
Matrix parity: FP64 accumulation roundoff.

M2: Frozen channel linear system.
Galerkin speedup: 17.61x.
SIMPLE kernel speedup: 3.19x.
Nodal inverse, Schur and Galerkin results bitwise identical.
Pressure PCG iteration counts identical.

M3: 20,736 tetrahedra, 60 nonlinear RANS cycles.
Median production: serial 0.264523 s, OpenMP 0.124602 s.
Final field relative differences below 1e-7.

M4: Re10M, 583,680 tetrahedra, 400 nonlinear cycles.
CPU wall Moody error: -0.020868%.
GPU wall Moody error: -0.021105%.
CPU developed pressure slope error: -0.612577%.
GPU developed pressure slope error: -0.616169%.
CPU median production: 5.093351 s.
CPU peak RSS: 2.371 GiB.

M5: Re10M, same mesh, preliminary 50-cycle results.
Pressure and scalar rtol: 0.1.
Full AMG snapshot reuse: 10 outer iterations.
L1 Jacobi omega: 1.0.
Mean production: 1.472996 s.
Median production: 0.900431 s.
Median AMG reuse cycle: 0.853784 s.
Seven pressure tolerance misses, zero scalar misses.
Full 400-cycle M5 validation pending.

## Execution

Build:
    bash BUILD_CPU_OMP_M3.sh

Channel verification:
    python PREPARE_CPU_OMP_M3.py
    python RUN_CPU_OMP_M3.py cases/cpu_omp_m3_channel.case

Pipe validation:
    python PREPARE_CPU_OMP_M4.py
    python RUN_CPU_OMP_M4.py cases/cpu_omp_m4_pipe50_re10m.case

AMG reuse and L1 Jacobi:
    python PREPARE_CPU_OMP_M5.py
    python RUN_CPU_OMP_M5.py cases/cpu_omp_m5_pipe50_re10m.case

M4 requires the original validated graded pipe mesh and case.
Generated cases and meshes are local, not committed.

CPU thread count is editable at runtime without recompilation.
GPU builds and mathematical formulation remain unchanged.
