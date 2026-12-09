# M6G3: parallel host CSR reduction and Schur preparation

Based on M6G2; no CUDA kernel, quadrature, or physical-model changes. Build using `bash BUILD.sh gpu` (CPU-only verification: `bash BUILD.sh cpu`).

- Native OpenMP two-pass row/column CSR restriction with fused boundary matrix-vector action, no intermediate row-sliced CSR. Preserves explicit zeros and original accumulation order.
- Shared free B/D graph where identical; direct component-major B packing without three SciPy slices; release direct Schur temporaries before SIMPLE.
- Parallel batches of original NumPy 3x3 inverse/eigenvalue operations, with single-thread BLAS. Scalar boundary elimination uses the same CSR restriction.
- Explicit `--host-threads 16` (default); `--host-threads 1` runs native serial; `--host-serial-reference` retains G2 SciPy path. Wall-distance threads independent (`--wall-threads 16`).
- Schur graph generation, transpose, coloring and the AMG algorithms remain unchanged. No claim of full host parallelization. Host Schur stage timing includes the direct CUDA Schur call; all subphase timings overlap the corresponding enclosing phase.
- Default on for generalized cases; case options `host_parallel`, `host_threads`. Existing editable cases retained. All benchmark commands force two full RANS cycles.

CPU verification: complete build/audits passed. CSR restrictions, boundary products, B packing and nodal LAPACK at 1/4/16 threads exact vs reference. Two full SST cycles on rotated 960 tets for coupled, full segregated and compact segregated; 7680 tets compact; all fields bitwise identical vs G2 host path and same PCG counts. Larger CPU-only run interrupted by runtime limit. CUDA not available here; no measured speedup or memory reduction claimed for full GPU run. Native CPU and GPU build paths both compile the new standalone OpenMP library.

Run: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python SCALE.py --backend gpu --mode segregated --rings 16 20 25 --cycles 2 --amg-backend pmis --smoother jacobi --momentum-sweeps 4 --momentum-moments --compact-walls --compact-segregated --wall-threads 16 --host-threads 16` and `python POST_SCALE.py`.
