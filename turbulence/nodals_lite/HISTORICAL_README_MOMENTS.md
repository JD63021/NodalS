# BF3 single-device assembly experiments 3 and 4

All three arms use the successful low-rank P1+BF3 factorization and restart from the same original DD6_BLOCK Sudo iteration-400 checkpoint (455030 tets). The lowrank control is the previously GPU-verified 27-point assembly, not the old generic BF3 kernel. The two experimental switches are separate compile-time variants, with no combined arm. No CPU wall assembly, lagging, precision reduction, distributed solve, or altered turbulence/pressure solve. One GPU, two full RANS cycles with one SIMPLE correction each.

* `analytic`: exact dynamic Galerkin convection and eddy-viscous diffusion via universal barycentric moments in the augmented basis. The integral is 6V product(alpha_i!)/(3+sum(alpha_i))!. Only 644 reference scalar moment coefficients are stored (448+196 FP64), plus transient per-block scalar-pair tensors. Static molecular diffusion and wall traction unchanged. The 27-point rule continues to evaluate SUPG/PSPG/grad-div. Degree 8 advection and degree 5 eddy-viscous integrands are not necessarily integrated exactly by the original 27-point Duffy rule. This is deliberately a quadrature change; compare against independent 6x6x6 Gauss Duffy integration of Galerkin terms with the original 27-point stabilization. It is not an exact match to the old discrete matrix.
* `stabilized`: reuse weighted P1/bubble stabilization moments for cross-block grad-div, SUPG and PSPG and pressure-gradient coupling. Galerkin terms and quadrature remain unchanged. Bubble/bubble terms still evaluated directly. All 27 points retained, same tau_M and tau_C. Algebraic equivalence up to rounding.

## GPU benchmark
```
cd ~/Downloads
tar xzf NODALS_BF3_MOMENTS_SERIAL.tar.gz
cd NODALS_BF3_MOMENTS_SERIAL
CUDA_VISIBLE_DEVICES=0 bash BUILD_MOMENTS.sh gpu
python BENCH_SUDO90_MOMENTS.py --prepare
xdg-open cases/sudo90_moments_bench.case
python BENCH_SUDO90_MOMENTS.py --device 0
python POST_MOMENTS.py
```
The build audits 225 element states per variant and compares native GPU results against same-variant CPU reference arrays before running the nonlinear GPU experiment. CPU libraries are audit references only, not part of GPU nonlinear assembly. Build prints ptxas usage. GPU compilation and performance not tested in creation environment. The runner never modifies the original DD6 solver or the earlier LR benchmark. The user must have the original DD6 iteration-400 checkpoint, case.json and mesh. Default paths are the exact previously used paths; use --prepare --run /absolute/run/path if relocated. Do not run simultaneous GPU jobs during timings. Warm cycle 2 is the primary comparison; report includes all production phases, pressure/scalar iteration counts, final field differences and tracked memory, with diagnostics separately timed. New per-block shared scratch/constant tables may affect occupancy; tracked allocations do not include register/shared-memory use or CUDA context.

## CPU verification
`bash BUILD_MOMENTS.sh cpu` followed by `python BENCH_SUDO90_MOMENTS.py --backend cpu --case cases/moments_cpu.case` reproduces the bundled 960-tet two-cycle test. Evidence in evidence_moments/. The CPU legacy AMG backend differs from the GPU PMIS backend. The small CPU benchmark did not demonstrate a robust performance gain for either variant; GPU data is needed. The first analytical microbenchmark uses independent high-order quadrature as its reference (do not compare its reported generic reference timing to other arms); compare only the measured low-rank variant timings. In a deliberately broad test suite, analytical integration changes A by as much as 12.88% relative Frobenius norm on an individual test state; native assembled A differences on the three random meshes were 0.26–1.52%. The stabilized variant agrees to rounding. Do not promote analytical integration to production without a full converged physical validation. Two cycles are a performance/equivalence test, not convergence. Existing unused G4B host helper compiler warnings are retained in build_cpu.txt; benchmark uses host backend, not that fused path.
