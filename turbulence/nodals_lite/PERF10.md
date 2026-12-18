# Experimental PERF10 steady RANS solver

This branch preserves the CUDA P1/P1 interior and BF3 wall solver tested on
the graded Re 10 million, 50D pipe. It uses centroid wall sampling, k–τ SST,
one SIMPLE pass, two forward sweeps each for momentum, k and τ, and PMIS
with fine refresh and hierarchy rebuild every 50 steps. Pressure PCG uses
rtol 0.1 and a cap of 20. Keep this experimental pending other geometries.
The resident path still requires the fixed pipe diagnostic configuration.

## Select precision

Run from `turbulence/nodals_lite` with the existing CUDA and Python environment.
The input is the original local PERF9 Pair_S_AMG50_PCG20.case or a matching
PERF10 case and its diagnostic NPZ mesh. These data are external to Git.
Without arguments the helper looks for the latest PERF9 pair1000 case under
the original home-directory layout. On another computer provide the case path
as the first argument and use `--mesh /path/to/mesh.npz` if needed.

```bash
export CUDA_ARCH=sm_86
export NVCC=/usr/local/cuda-12.2/bin/nvcc
python perf10_cases.py
python wall_sst/run_wall_sst.py perf10_local/pipe_fp32.case --no-monitor
python wall_sst/run_wall_sst.py perf10_local/pipe_fp64.case --no-monitor
```

The generator preserves the input physical parameters and tolerances. It sets
the test length to 1000 and reporting to every 100 with residuals every 10.
It drops the optional external audit checkpoint. It will not overwrite edits.
Use a fresh process for each run. Both cases set `perf10_pair_s` to true.

| Local arithmetic | REF / fp64 | E / fp32 |
|---|---|---|
| fp32_bulk_momentum | false | true |
| fp32_bulk_scalar | false | true |
| fp32_bulk_nut | false | true |

All three JSON booleans can be edited independently. Names refer only to
interior element arithmetic. Both modes retain FP64 global accumulation,
matrix storage and solution fields. Both use the same existing BF3 full32
wall option and the same linear solver implementation. Neither mode changes
the whole solver to a single arithmetic type. Expect PERF10 mask 0 for REF
and 7 for E, PERF9 plan kind 4 and scalar kind 1. No previous worktree is
needed after generating cases with valid local paths.

## Pipe comparison on RTX 3060

Reported 2026-12-18 on 583680 tets and 101169 nodes. MIUPS counts millions
of tetrahedra per second per complete production outer step. Late means
steps 501–1000 and includes AMG rebuilds.

| Measurement | PERF9 Pair_S | PERF10 E |
|---|---:|---:|
| Late ms/outer | 138.159 | 111.044 |
| Late RANS MIUPS | 4.225 | 5.256 |
| Loop seconds | 155.355 | 128.888 |
| First sampled pass | 730 | 760 |
| Production seconds to pass | 103.897 | 87.865 |
| Pressure misses after step 50 | 0 | 0 |
| Final normalized continuity | 0.00411 | 0.00621 |
| Final wall friction error, % | -0.07852 | -0.07923 |
| Final developed pressure gradient error, % | -2.178 | -2.179 |
| Final outlet flux error, % | 0.00001321 | -0.0005889 |

Both passed all last ten samples using maximum field change below 0.001
and normalized momentum and continuity at most 0.01. At step 1000 the relative
L2 differences for u, p, k, τ and eddy viscosity were 4.718e-6, 1.548e-5,
2.622e-5, 5.081e-5 and 3.582e-5. E had 46 pressure misses during startup.
Continuity and net flux deserve monitoring. The pressure gradient was still
evolving at step 1000. This establishes agreement on one case, not general
mesh independence or asymptotic convergence.
