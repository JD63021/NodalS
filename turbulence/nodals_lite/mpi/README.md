# NodalS Lite MPI CPU solver

This experimental backend runs steady, incompressible tetrahedral SST RANS with coupled P1 velocity, continuous P1 pressure, BF3 wall correction and reciprocal omega (tau). It builds on the [OpenMP CPU branch](https://github.com/JD63021/NodalS/commit/f4b0b17c344823cb1c843052f2f55a9ade098188). The original OpenMP and CUDA sources and build locations are unchanged.

## Build and run

On Ubuntu, install a C++17 compiler, an MPI implementation with development headers, Python 3 and NumPy. The MPI runner and scaling benchmark do not require SciPy. The following commands assume Open MPI. Run them from the repository root.

```bash
sudo apt-get install build-essential openmpi-bin libopenmpi-dev python3-numpy
cd turbulence/nodals_lite
NATIVE=1 bash mpi/build.sh
export MPIEXEC_FLAGS="--map-by core --bind-to core"
python3 -u mpi/run.py mpi/channel.case --ranks 4 --vtu-every 60
```

Omit `NATIVE=1` for a portable build. The build creates the solver, the AMG test and the wall distance library in `build/cpu_mpi`. Python launches MPI once. Run Python directly. The C++ solver uses one process per core and the initial wall distance search uses OpenMP. The MPI worker requires neither CUDA nor an external AMG package.

The included editable case generates the 20,736-tetrahedron channel from the original M3 mesh generator. Existing M3/M5 JSON case files with the same physics and NPZ schema also work. Relative file paths are resolved from the launch directory. For example, with the original M5 case and its mesh present locally, run

```bash
python3 -u mpi/run.py cases/cpu_omp_m5_pipe50_re10m.case --ranks 16 --steps 20
```

For a fixed-rank scaling study, run the same input at each rank count. Start with one rank to measure speedup against serial execution of the MPI code.

```bash
python3 -u mpi/scale.py --channel 48 20 20 --steps 12 --ranks 1 2 4 8 16
```

For a local production case, replace `--channel 48 20 20` with the path to the case. Results include a separate folder per run, pressure and scalar tolerance misses, relative field differences, the initial AMG setup time and a summary in `scaling.json`. Use physical cores first. Small partitions can spend more time communicating than computing.

## Controls and output

- `ranks` or `--ranks` sets MPI processes. `MPIEXEC` changes the launcher executable. `MPIEXEC_FLAGS` supplies extra launcher options.
- `--steps N` forces N additional outer iterations. Otherwise the case controls stopping. With `fixed_iterations=false`, the solver checks flow, k and tau relative changes from iteration 20 onward. A non-null `global_rtol` also checks both reassembled nonlinear residuals. Exit code 3 means the iteration cap was reached. A uniform initial flow can have almost zero initial continuity residual. Check `nonlinear_cont_abs` before interpreting a large normalized ratio.
- `pressure_rtol` and `scalar_rtol` are relative to the initial linear residual. True residuals are recomputed before relaxing or limiting the solution. The included channel uses 0.001 for both.
- `amg_rebuild_every` selects the numeric refresh interval, default 10. The first iteration builds the transfers. Iterations 11, 21 and so on update every level using the same transfers. Set the interval to 1 for a numeric refresh every iteration. The current Schur operator is assembled every iteration. The cached hierarchy only preconditions PCG.
- `amg_sweeps` controls both pre- and post-smoothing. The default is two L1 Jacobi sweeps on each side with `amg_l1_omega=1`.
- Each run gets a new timestamped folder under `output`. It contains `launch.case`, `partitions.json`, live `history.jsonl`, `history.json`, `result.json` and `checkpoint.npz`. The last checkpoint is always written. `checkpoint_every`, `archive_checkpoints` and `vtu_every` control periodic output. VTU includes the BF3 centroid velocity. `--restart PATH` accepts an NPZ checkpoint in original mesh order, including one from a different rank count. Restart rebuilds AMG and resets residual normalization.
- `pipe50_diagnostics=true` needs section nodes, triangles, areas, axial coordinates, unit axis and diameter in the mesh. The solver reports axial wall friction and computes the pressure slope over 40–80% of the length, four pressure and wall friction intervals, and section flux errors at saved diagnostic steps.

## Distribution and limits

The launcher orients tetrahedra, validates boundary tags, computes exact nearest-wall distances, colors the free-node graph and partitions nodes by weighted recursive coordinate bisection. Each rank reads its own subset of incident cells. Elements crossing partitions are evaluated on each incident rank so each owner assembles complete rows. The reported interface overhead counts these extra cell evaluations. Mesh preprocessing and final NPZ/VTU writing use a single Python process and require host memory for the complete mesh. Use a shared output directory if running across nodes. Testing covered one CPU host.

Each worker uses the original interior moments, FP32 BF3 wall volume kernels, FP64 wall laws, accumulation, k/tau transport and viscosity projection. Interior scatter slots, static operators and lumped mass are cached. The momentum predictor uses globally colored block Gauss–Seidel with exchanges after each color. The two scalar BiCGStab solves use distributed matrix-vector products and global reductions. The driver currently supports one SIMPLE correction per outer iteration, the block momentum Schur approximation, and wall/inlet/outlet tags. Slip, thermal and generalized multiport configurations have separate solver paths in the project and are outside this implementation.

For pressure correction, B denotes the free-velocity divergence operator, Q the inverse of the symmetric part of each free nodal 3×3 momentum block, and C the PSPG pressure block. Each rank assembles owned rows of `C + B Q Bᵀ` with imported remote stencils. AMG uses parallel maximal-independent-set aggregation, smoothed interpolation with at most four entries per row, transpose restriction and distributed Galerkin products. The FP64 V-cycle exchanges ghost values on every distributed level. Only the terminal system of at most 80 unknowns is replicated for Cholesky. Full fields are gathered for requested output. The aggregation and precision differ from M5, so iteration counts and roundoff can differ.

## Verification

```bash
mpiexec -n 4 build/cpu_mpi/test_amg
python3 mpi/verify.py --ranks 4
python3 mpi/verify.py --ranks 8
```

The standalone test checks transfer adjointness, Galerkin products, reuse, refresh and true residuals for a known solution. It also exercises a rank with no rows. The RANS test compares all five fields against one rank, verifies refresh cadence, reads the output and repartitions a restart. To compare with an M5 channel checkpoint, use `--steps 60 --reference PATH` with the matching settings.

### Observed channel results

The 20,736-tetrahedron case ran 60 fixed iterations on a Linux virtual CPU host with GCC 14 and Open MPI 5.0.7. With four MPI ranks it averaged 84.67 ms per production iteration. The existing four-thread M5 path averaged 242.32 ms using the same channel, pressure and scalar tolerances, L1 Jacobi and refresh interval. This comparison includes changes to assembly, linear algebra and AMG. It does not isolate the effect of MPI. The reference used the native OpenMP kernels with JIT decorators disabled on unused Python reference routines.

| Quantity at iteration 60 | M5, 4 threads | MPI, 4 ranks |
| --- | ---: | ---: |
| Kinematic pressure drop (m²/s²) | 0.049316833 | 0.049316819 |
| Mean wall y+ | 89.41739 | 89.41739 |
| Total pressure iterations | 462 | 333 |
| Pressure / scalar tolerance misses | 0 / 0 | 0 / 0 |

The largest relative L2 field difference against the four-thread reference was 3.12e-7 or less, in pressure. The one- and four-rank MPI solutions differed by less than 2e-14. The separate 12-step eight-rank test differed from one rank by at most 3.68e-6. These are fixed-step regression checks. They do not establish nonlinear convergence or physical accuracy. The 5,184-tet rotated pipe test exercised section diagnostics on one and three ranks. The original 583,680-cell Re 10 million pipe mesh is external to the repository and was not tested here.

### Measured scaling

A separate 115,200-tet, 21,609-node channel ran 12 iterations per rank count with one pinned process per virtual CPU. All runs used the hierarchy 21,609 → 7,676 → 1,347 → 220 → 62 and 153 total PCG steps with zero pressure and scalar tolerance misses. Timings include initial AMG construction and the iteration 11 refresh. They exclude mesh preparation, static setup, diagnostic reassembly and output. See [the recorded results](scaling.json) for wall time and field differences.

| Ranks | Mean ms/iteration | Speedup | Initial AMG setup ms | Median pressure solve and correction ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 898.47 | 1.00× | 957.14 | 135.06 |
| 2 | 650.41 | 1.38× | 626.01 | 106.93 |
| 4 | 507.36 | 1.77× | 392.36 | 80.69 |
| 8 | 1165.89 | 0.77× | 668.70 | 378.77 |

Four ranks performed best in this short run. Eight ranks regressed on this host. Rerun the scaling command with the intended mesh and CPU placement before choosing a production rank count.
