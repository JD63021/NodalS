# S3: independent scalar interior/wall execution (experimental)

Base: P12 serial, with full32 split momentum wall kernels, FP64 wall law,
S1 direct scalar reconstruction, S2 dedicated viscosity projection, P1/P2
host caches, coupled MCGS and AMG10. No change in scalar transport equations,
scalar BCs, quadrature, nonlinear update order, precision or Krylov solve.

`scalar_execution=mixed` retains the existing S1 kernel. `split` uses
separate specialized FP64 scalar kernels, each one thread per tetrahedron.
Interior specialization uses four quadrature points and removes all BF3
velocity correction branches. The wall specialization uses 27 points and
retains all BF3 faces. Original element IDs address the packed distances and
CSR assembly. Fixed cell groups built once on the host; the concatenated
int32 index list is uploaded per scalar pass and freed after it. No saved
quadrature-point fields or lagged coefficients. List cost 4 bytes per cell
on host and transiently on device (1.82012 MB for 455030 cells). It is not
necessarily present during the peak allocation phase. Scalar solves and S2
viscosity kernel are untouched. This experiment does not yet introduce a
warp-cooperative wall scalar kernel.

Use the existing validated P12 simple/host libraries and rebuild RANS only:

```
CUDA_VISIBLE_DEVICES=0 bash BUILD_SCALAR_S3.sh gpu "$HOME/Downloads/NODALS_PRESSURE_P12_SERIAL"
python BENCH_SUDO90_SCALAR_S3.py --prepare
xdg-open cases/sudo90_scalar_s3_bench.case
python BENCH_SUDO90_SCALAR_S3.py --device 0
python POST_SCALAR_S3.py
```

Both arms use P1/P2, the split-wall momentum path and AMG10; they start from
the same original Sudo checkpoint and execute two full outer cycles each.
Compare warm cycle two. Timings include list upload and synchronized split
launches. Peak native bytes are tracked allocations, not total process VRAM.

CPU verification: 54 synthetic multi-element states (864 element states),
all wall masks, all-wall/all-interior cases, packed and dense distances,
three velocity scales and anisotropies. Max relative matrix/RHS/projection
difference 0.0. Two-cycle 960-tet CPU regression max final relative L2
field difference 1.60e-9; iteration counts identical. CPU scalar assembly
2.657 ms mixed vs 2.619 ms split in one warm measurement; not a speed claim.
CUDA compiler/device unavailable here. GPU compile and timings remain pending.
