# FP64 wall-state profiling experiment (single GPU)

Independent clone of the NodalS-lite serial milestone. No changes to Spalding law,
centroid sampling, wall-state omega blend, 45 bisection steps, FP64 traction or
wall-state arithmetic, full32 BF3 volume, S1 scalar assembly or S2 projection.
Both arms use AMG10; current physical matrices rebuilt every outer iteration.

The fused control retains the original full32 kernel. Split arm launches three
synchronized stages: BF3 volume+scatter, FP64 wall-state evaluation (geometry and
field reload, sampling, bisection, beta/y+/omega), FP64 traction+scatter (geometry
and CSR slot reload). State and traction kernels use one thread per wall-owning
cell, looping over all its wall faces. They reuse the existing compact wall-state
array. These are elapsed kernel-stage timings including launch/synchronization,
not exact internal timings of the fused kernel or of the exponential alone.
Split changes scheduling and summation order, so compare matrices and fields.

```bash
CUDA_VISIBLE_DEVICES=0 bash BUILD_WALL_PROFILE.sh gpu
python BENCH_SUDO90_WALL_PROFILE.py --prepare
xdg-open cases/sudo90_wall_profile_bench.case
python BENCH_SUDO90_WALL_PROFILE.py --device 0
python POST_WALL_PROFILE.py
```

Default preparation uses the original DD6 it400 checkpoint, mesh and case (same
455030 tetrahedra used in prior benchmarks); --run accepts its directory.
Each arm starts from that same checkpoint, runs two full outer cycles with one
SIMPLE correction each, and records the second as the warm measurement.

CPU verification: all 16 face masks, 3 stretches, 4 velocity scales, 384 element
evaluations per arm, with shared-node accumulation. A maximum relative difference
1.084e-16; B,D,G,C,RHS and wall-state arrays identical. Two-cycle 960-tet CPU
restart: max field relative difference 2.01e-8, matching linear iteration counts.
CPU uses legacy AMG. CUDA compilation and performance must be checked on the GPU.
No GPU speedup or internal wall-law timing is claimed by the CPU tests.

The production runner remains the previously validated implementation; this
experimental switch is exposed only through the two-cycle run_general runner.
