Install into the existing successfully built NODALS_SCALAR_S3_SERIAL directory.
No CUDA or native library changes; this patch adds a production runner based on the
previous validated Sudo AMG10 runner and the exact S3 benchmark execution flags.
Fresh start from original iteration-zero potential file; no converged restart.
400 fixed outer iterations, AMG10, coupled MCGS, original stabilization 1/1/1,
full32 BF3 volume, FP64 split wall state/traction, FP64 S1/S3 scalar assembly,
S2 projection and P1/P2 pressure caches. No additional VMS stresses.
Checkpoint every 100 and VTU every 10, live history and timing/memory diagnostics.
Plots depend on original local DD6 Sudo reference directory and VTK Python;
optional overlays use original DD6 and previous serial run at matching iteration.
Numeric postprocessing works independently of the plotting dependencies.
CPU production plumbing tested for 12 nonlinear iterations on 960 tets using
legacy AMG, a saved initial velocity and actual S3/P1/P2 paths. All 12 iterations
completed, P1 builds/hits 5/55 and P2 builds/hits 1/11; outputs and divergence
postprocessing passed. GPU full-run convergence/performance not yet tested.
Tracked memory does not measure total VRAM. Full run at fixed outer count does
not assert a convergence flag; inspect residuals and physical metrics.
