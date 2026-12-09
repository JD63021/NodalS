# M6F: exact affine momentum moments and separated CUDA launches

Based on M6DE, retaining PMIS and all existing cases. `fast_interior=2` selects the new backend (`--momentum-moments` in SCALE.py); `--fast-interior` selects the previous M6DE backend. `--momentum-sweeps` overrides the fixed GS sweep count, default 4. Compact momentum uses lagged cross terms, still restricted to one SIMPLE cycle per outer update. Use `--compact-segregated` without `--persistent-flow` to avoid duplicate retained buffers. `--momentum-moments` requires four-point stabilization mode, not legacy/high stabilization/full quadrature. Wall-tagged elements use the existing generic kernel and original quadrature. CPU dispatch uses the same element moment formulas; separate CUDA launches are untested locally.

The new kernel computes integrated P1 advection and turbulent Galerkin viscosity analytically. It reuses sixteen scalar pair moments across components; SUPG/PSPG/grad-div use exactly the previous four quadrature points and coefficients. Static molecular diffusion and divergence caches, wall integration and SST scalar assembly are unchanged. The extra grouping arrays use 4 bytes/tet on GPU during dynamic assembly, plus host grouping vectors. No new global per-pair scatter cache. With persistence disabled the group lists are rebuilt on each assembly call.

CPU validation: test_m6f.py includes rotated, anisotropic (1000:1 coordinate scaling), mixed/all-interior/all-wall masks, BF3 on/off, varied stabilization settings and persistent/compact modes. All operator errors <= 5.93e-16. Two-cycle rotated 960-tet CPU SST regression with legacy AMG: no pressure/scalar misses; differences vs M6DE <= 1.42e-7 relative in pressure, <=1.47e-8 velocity; not a convergence test. No nvcc/device available for GPU validation here. Build on workstation imports pinned original PMIS as before.

```
bash BUILD.sh gpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python SCALE.py --backend gpu --mode both --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --momentum-sweeps 4 --momentum-moments --compact-walls
python POST_SCALE.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python SCALE.py --backend gpu --mode segregated --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --momentum-sweeps 4 --momentum-moments --compact-walls --compact-segregated
python POST_SCALE.py
```
