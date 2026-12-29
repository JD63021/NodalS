# NodalS Lite MPI CPU solver

This experimental backend runs steady, incompressible tetrahedral SST RANS with coupled P1 velocity, continuous P1 pressure, BF3 wall correction and reciprocal omega (tau). It builds on the [OpenMP CPU branch](https://github.com/JD63021/NodalS/commit/f4b0b17c344823cb1c843052f2f55a9ade098188). The shared scalar routine has an optional MPI specialization. Existing OpenMP and CUDA callers keep their default implementation and build locations.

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

## Inexact SIMPLE on the 115,200-tet channel

After pulling this version, rebuild once with `NATIVE=1 bash mpi/build.sh` from `turbulence/nodals_lite`. The partition configuration format has changed. Run these two cases on the same 48 × 20 × 20 grid. The first command uses rank-local forward Gauss–Seidel and the second uses the original tighter solves.

```bash
export MPIEXEC_FLAGS="--map-by core --bind-to core"
python3 -u mpi/scale.py mpi/channel_fgs.case --steps 12 --ranks 1 2 4 8 16
python3 -u mpi/scale.py mpi/channel.case --channel 48 20 20 --steps 12 --ranks 1 2 4 8 16
```

| Per outer iteration | channel_fgs.case | channel.case |
| --- | --- | --- |
| Momentum | 2 local forward 3×3 block sweeps | 2 globally colored 3×3 block sweeps |
| k and τ | 2 forward sweeps each | Diagonal-preconditioned BiCGStab, relative tolerance 0.001, cap 150 |
| Pressure | AMG-PCG, relative tolerance 0.1, cap 60 | AMG-PCG, relative tolerance 0.001, cap 150 |
| AMG smoothing | 1 pre and 1 post | 2 pre and 2 post |
| AMG coefficients | Fine level every step, all levels every 50 | All levels every 10 |

Both cases retain one SIMPLE correction, momentum damping 0.9, pressure relaxation 0.7 and field relaxation 0.5. The inexact case takes the sweep counts and pressure tolerance from the fast GPU path, with the adaptive GUI's PCG cap of 60. It keeps the MPI pressure hierarchy, arithmetic, boundary conditions and channel physics.

- `sweep_order=local` visits the owned rows in original node order. Earlier updates are used immediately inside the rank. Values owned by other ranks stay fixed through each sweep, followed by a neighbor exchange. Velocity components are updated together using the nodal inverse. Prescribed inlet values and wall τ remain fixed. Relaxed fields are synchronized again before the next operation.
- `--sweep-order colored` selects globally colored Gauss–Seidel for both momentum and fixed-sweep scalars. Each color is synchronized before the next. Use this option to compare fields across rank counts with a consistent update order. Local sweeps change the finite-iteration solution when the partition changes.
- `scalar_solver=fgs-fixed` requires positive `k_sweeps` and `tau_sweeps`. Linear residual ratios are measured before limiting and relaxation. They are diagnostic and can exceed one. The JSON value of `scalar_misses` is null. The original default for cases without a solver selection is `bicgstab`.
- `scale.py` prints mean stage times in milliseconds. `phase_mean_ms` includes initial AMG setup and all updates. `reuse_mean_ms` excludes full refresh steps. Each phase uses its own slowest rank, so the columns may sum to more than the total. The pressure column includes PCG, AMG applications and the flow correction. The Schur column includes the momentum predictor.

Twelve steps measure throughput. For runs of at least 20 steps, `scale.py` also reports the first full momentum update with all three field changes below `outer_rtol` and the elapsed production time to that point. This check excludes the optional global residual criterion. Check longer runs on the same mesh for field agreement, nonlinear residuals and net flux before selecting a production configuration.

```bash
for c in channel_fgs channel; do
    python3 -u mpi/scale.py "mpi/$c.case" --channel 48 20 20 --steps 200 --ranks 16
done
```

## Shared momentum assembly

The Picard predictor holds the advecting velocity and viscosity fixed during a linear solve. Convection of the unknown velocity and the vector Laplacian are implicit. On interior tetrahedra the solver builds one scalar convection–diffusion contribution per node pair and adds it to the x, y and z diagonal blocks. Molecular diffusion is static. The wind and turbulent vector diffusion use the latest available fields every iteration. The predictor still solves coupled 3×3 nodal blocks, including the cross-component stresses.

The single-wall BF3 kernel shares viscous contractions across components and both bubble coupling directions. Multiple wall faces use the original kernel. Momentum, k and τ use the same precomputed scatter offsets. The two turbulence matrices are assembled separately with their current coefficients.

`momentum_refresh_every` defaults to 1. With `--momentum-refresh-every 2`, steps 1, 3, 5 and so on rebuild the interior transpose-gradient and trace stresses, grad-div, SUPG and PSPG terms, including stabilized velocity–pressure couplings. Intermediate steps keep these contributions in the matrix with the last refreshed coefficients. The wall elements, traction, wall τ, Schur approximation, pressure solve, k, τ and eddy-viscosity projection all run every step. AMG has its own refresh schedule.

A restart always begins with a full update. Diagnostic residuals use a fresh assembly without changing the cache. Automatic stopping is checked only on a full update. Intervals above one allocate another copy of the four local flow blocks, about 16 doubles per local scalar matrix entry. Large intervals can affect convergence. Compare the same rank count, residuals and pressure drop before choosing an interval.

```bash
for interval in 1 2; do
    python3 -u mpi/scale.py mpi/channel_fgs.case --steps 12 --ranks 1 2 4 8 16 \
        --momentum-refresh-every "$interval"
done
```

The momentum table splits the mean into interior and BF3 wall work, and reports the mean total assembly time for full and lagged updates separately. Only the total includes wall τ exchange and initial residual norms. Phase maxima can occur on different ranks. The per-step history records `momentum_refresh`, `bulk_assembly_s` and `wall_assembly_s`.

## Vectorized SST and BF3 assembly

On x86 CPUs with AVX2, build with `NATIVE=1 bash mpi/build.sh`. The worker prints `AVX2 assembly (4 SST / 8 BF3 cells)` when the vector kernels are active. The JSON history and scaling summary record `assembly_avx2`. The portable path remains available on other targets and with `SIMD=0 NATIVE=1 bash mpi/build.sh`. Native builds should run on CPUs supporting the instruction set used for compilation.

- One rank processes four tetrahedra at a time for k, τ and the eddy-viscosity projection. All three use FP64. Mesh gradients and metric coefficients are packed once at startup. The k kernel computes the strain magnitude and the strain factor for production from the corrected velocity. These values are valid through the two scalar solves and the projection because velocity stays fixed. Interior P1 cells have constant strain. Wall cells store it at each active quadrature point.
- τ still uses the updated k after the halo exchange. Projection uses both updated fields. SST blending and diffusivity are evaluated with the fields of each pass. If the viscosity limiter cannot activate in any lane even at the upper bound of the second blending function, its evaluation can be skipped. No extra outer iteration lag is applied.
- The BF3 volume operator processes eight single-wall cells at a time, grouped by local face. It keeps the existing FP32 arithmetic. Geometry, the wall law, traction and final matrix accumulation stay FP64. The default rule has 24 nonzero weights in 27 slots. The legacy rule uses all 27. The original kernels handle incomplete batches and multi-wall cells.
- Packing uses extra local memory for geometry and strain. Grouping by wall face changes summation order. Small differences can propagate into pressure coarsening and PCG iteration counts. Compare fields at fixed ownership and the same momentum refresh interval.

To repeat the 115,200-tet test with local sweeps and two-step momentum refresh, run

```bash
NATIVE=1 bash mpi/build.sh
export MPIEXEC_FLAGS="--map-by core --bind-to core"
python3 -u mpi/scale.py mpi/channel_fgs.case --momentum-refresh-every 2 --steps 12 --ranks 1 2 4 8 16
```

## Comparing pressure solve and correction

The default `baseline` keeps the original pressure algorithm. All modes keep the case pressure tolerance, PCG cap and refresh schedule. PCG directions, dot products, solution updates and the final residual check against the full current Schur matrix use FP64.

- `overlap` posts neighbor exchanges before processing rows with entirely local columns. It then waits and processes boundary rows. This applies to Schur products, AMG smoothers and both grid transfers. PCG updates the root right-hand side in place and accumulates the residual norm while updating the residual.
- `compact` includes those changes and uses an additional sparse representation for AMG smoothing. On the symmetric Schur and Galerkin operators, it stores one local off-diagonal triangle, applies both contributions locally and keeps the full off-rank stencil. Local accumulation order can change roundoff. The packed values refresh with their own level. Full matrices remain available for Galerkin updates and PCG, so the extra representation costs memory and setup time.
- `schur` extends `compact` to the search-direction product inside PCG. If the finest level was refreshed this step, it reuses the packed FP64 values. When fine smoothing is lagged, the worker repacks current Schur values once per solve using the same indices. The lagged preconditioner keeps its own coefficients. A root with at most 80 unknowns uses full CSR and a direct preconditioner.
- `mixed` extends `schur` with FP32 smoothing, transfer matrices, cycle vectors and halo messages. AMG builds its hierarchy and Galerkin products in FP64. The coarsest dense reduction and Cholesky solve also use FP64. Each cycle converts the PCG residual to FP32 on entry and returns the preconditioned vector in FP64. The full CSR residual check remains independent of both compact packing and V-cycle precision.
- All optimized modes reuse the pressure increment halo from the true residual check. A precomputed index maps mesh neighbors to the wider Schur stencil. One pass applies all three components of the static gradient. One neighbor exchange synchronizes all four corrected flow fields.

Rebuild after pulling. Run the small distributed operator checks, then compare the original three modes at fixed ownership on the 1,997,028-tet channel. The first command block assumes the working directory is `turbulence/nodals_lite` and Open MPI is installed.

```bash
export MPIEXEC_FLAGS="--map-by core --bind-to core"
NATIVE=1 bash mpi/build.sh &&
mpiexec --map-by core --bind-to core -n 4 build/cpu_mpi/test_amg &&
python3 -u mpi/scale.py mpi/channel_fgs.case --channel 198 41 41 \
    --momentum-refresh-every 2 --steps 12 --ranks 4 16 --compare-pressure --memory
```

`--compare-pressure` runs baseline, overlap and compact in sequence for each rank count. Each has its own result directory. Speedup and field differences refer to that rank count's baseline. `scaling.json` records timings, iteration counts, tolerances missed, memory when requested, and relative L2 differences for velocity, pressure, k, τ and eddy viscosity. Compare the total time and PCG count as well as time per cycle. Repeat close results before selecting a mode.

For a single mode use `--pressure-mode baseline|overlap|compact|schur|mixed` with `run.py` or `scale.py`. Add `--pressure-profile` for the detailed tables. The equivalent case keys are `pressure_mode` and `pressure_profile`. Comparison mode enables the profile automatically.

### Comparing Schur products, mixed precision and interpolation

Run this from `turbulence/nodals_lite` with Open MPI. The comparison uses the 1,997,028-tet grid. The four variants run sequentially on each set of cores. Each saves its own result directory.

```bash
export MPIEXEC_FLAGS="--map-by core --bind-to core"
NATIVE=1 bash mpi/build.sh &&
mpiexec --map-by core --bind-to core -n 4 build/cpu_mpi/test_amg &&
python3 -u mpi/scale.py mpi/channel_fgs.case --channel 198 41 41 \
    --momentum-refresh-every 2 --steps 12 --ranks 1 4 16 --compare-mixed --memory
```

| Output label | PCG Schur product | AMG smoothing and transfers | Maximum entries per interpolation row |
|---|---|---|---|
| compact | Full FP64 CSR | Compact FP64 smoothing, FP64 transfers | 4 |
| schur | Compact FP64 | Compact FP64 smoothing, FP64 transfers | 4 |
| mixed | Compact FP64 | Compact FP32 smoothing, FP32 transfers | 4 |
| mixed-p3 | Compact FP64 | Compact FP32 smoothing, FP32 transfers | 3 |

The `--amg-interp-max` option on `run.py` and `scale.py` sets the case key `amg_interp_max` from 1 to 4. The default is 4. The cap includes the home aggregate. Each row keeps its strongest other entries and adds discarded weights to the home entry, preserving the smoothed row sum. Restriction is the transpose of this interpolation. The cap applies to every nonterminal level. With `--compare-mixed` the first three variants always use 4. The last one uses 3 by default, or use `--amg-interp-max 2` to try a tighter cap. To repeat the last variant alone use `--pressure-mode mixed --amg-interp-max 3`.

Read the first table for time and field differences against `compact` with the same ownership. Read the last table for pressure and total scaling against the first rank count in each variant. PCG+corr includes all V-cycles and the full residual check. AMG-up is a separate time for construction and numeric refresh. L1 A nnz counts entries on the first coarse level. Operator complexity is the sum of the matrix entry counts across all levels divided by the fine matrix count.

A narrower transfer can make each V-cycle cheaper while increasing PCG iterations. Check total time, misses, maximum true relative residual, field differences, pressure drop and flux error before selecting a mode. The 12-step timing includes the initial build. Check convergence over a longer run before adopting a new setting. FP32 saves traffic inside the cycle. Peak RAM can increase because of the additional fine FP32 copy and transfer buffers. No change to the default mode is required to run this comparison.

### Scaling the mixed solver to 16 physical cores

From `turbulence/nodals_lite` on an Open MPI machine, run the distributed operator test, a small RANS check and then the 1,997,028-tet channel. The final command runs 20 cases sequentially. Each writes a separate checkpoint. The scaling summary is updated after each run.

```bash
export MPIEXEC_FLAGS="--map-by core --bind-to core"
NATIVE=1 bash mpi/build.sh &&
mpiexec --map-by core --bind-to core -n 4 build/cpu_mpi/test_amg &&
python3 -u mpi/verify.py --cores --ranks 4 &&
python3 -u mpi/scale.py mpi/channel_fgs.case --channel 198 41 41 \
    --momentum-refresh-every 2 --steps 12 --ranks 1 2 4 8 16 --compare-cores --memory
```

The short `--cores` check uses the 115,200-tet channel, three colored steps, a pressure target of 1e-8 and a two-step hierarchy update interval. It checks true residuals, fixed-step fields, index use and reduction counts. The main comparison uses local GS, the original inexact pressure tolerance and four interpolation entries per row. The changes are cumulative.

| Variant | Packed indices | PCG reductions | Partition |
|---|---|---|---|
| mixed | int32 | standard | weighted |
| index16 | auto | standard | weighted |
| batched | auto | batched | weighted |
| planes | auto | batched | planes |

- `--packed-indices auto` stores local upper-triangle columns in 16 bits on levels with at most 65,536 owned rows per rank. Larger local blocks retain 32-bit columns. Remote indices, row offsets and full CSR matrices stay wide. A boundary list skips rows with no remote coefficients after the halo wait. This option needs compact, schur or mixed mode.
- `--pcg-reductions batched` combines ten FP64 scalar products in one MPI sum per normal PCG iteration. It multiplies the current preconditioned residual by the Schur operator and updates the product of the search direction using linearity. The batch includes the terms for the curvature and an estimate of the next squared residual norm. A direct norm reduction confirms possible convergence. Curvature cancellation triggers a direct product reduction. The initial RHS norm and final independent FP64 CSR check remain. Extra local work and one extra vector can outweigh synchronization savings on small rank counts.
- `--partition planes` favors whole layers of nodes. On a Cartesian product mesh the cut follows the axis with the most node planes. Other meshes use the longest physical axis. A cut snaps to a plane boundary only when both child work estimates are within 5% of their weighted targets and each child has enough nodes. Ownership can change, so compare PCG counts and eventual convergence as well as fixed-step differences.

To run just the last configuration use `--pressure-mode mixed --amg-interp-max 4 --packed-indices auto --pcg-reductions batched --partition planes --pressure-profile` in place of `--compare-cores`. The corresponding case keys are `packed_indices`, `pcg_reductions` and `partition`. Defaults are `int32`, `standard` and `weighted`.

The final tables report wall time per step, time on steps without a full hierarchy update, millions of tetrahedra per second (MIUPS), and pressure speedup relative to the first rank count and to four ranks. Each speedup uses the same variant. A value above 1 in the 16-rank `vs 4 x` column means PCG plus correction got faster than at four ranks. Compare absolute times too. The first table compares fields to mixed at the same rank count. In the second table, Calls counts PCG scalar MPI reductions across all steps, excluding coarse solves and halos. The 16b M column counts millions of packed local 16-bit indices. Ghost counts cover the two finest matrices across all ranks. Extra % is the percentage of redundant interface tetrahedra. Max rel is the largest true relative pressure residual over the run.

### Reading the pressure profile

- The main table uses the maximum across ranks separately for each stage. PCG and correction maxima may occur on different ranks. The AMG update column includes building and refreshing preconditioner data, including packing. The V-cycle runs inside PCG.
- The detailed table averages across ranks and outer iterations. PCG includes V-cycles, Schur search-direction products, vector work, dot products and a true residual check. The check includes the final full matrix multiply. Correction includes relaxation, synchronization and the field-change norm.
- The MPI columns are nested times. Post covers packing and starting PCG halo exchanges. Wait is time in the corresponding waits. Dots covers PCG scalar reductions, including the last norm. Coarse MPI covers the terminal right-hand-side reduction. Corr MPI includes packing, synchronization and the change reduction. Waiting can include load imbalance. Timers alone do not measure memory bandwidth.
- The level table gives the global number of rows, matrix entries, smoother entries read per multiply, interpolation entries and ghost indices. The terminal level uses dense Cholesky and reports its original matrix count. Times are per V-cycle, excluding child levels. Nonterminal levels include their own transfers and smoothing. Halo wait is part of each level time. Diagnostics are reduced together after the production timer stops.

## Measuring RAM on the 998,514-tet channel

After rebuilding the worker, run from `turbulence/nodals_lite`. This grid has 176,400 nodes and uses the case's existing grading. The target is a fixed-step throughput and memory comparison.

```bash
NATIVE=1 bash mpi/build.sh
export MPIEXEC_FLAGS="--map-by core --bind-to core"
python3 -u mpi/scale.py mpi/channel_fgs.case --channel 99 41 41 \
    --steps 12 --ranks 1 2 4 8 16 --momentum-refresh-every 2 --memory
```

`--memory` works with both `run.py` and `scale.py`. A case can also set `measure_memory` to true. Values printed in MiB are saved in KiB under `memory` in `result.json` and `scaling.json`.

- **Host and preparation** — Linux total and available RAM and free swap on the launch host before mesh generation. Python resident memory and its high-water mark through preparation are separate from the MPI worker figures. These readings exclude the parent scaling driver and the MPI launcher. Host availability also reflects unrelated processes and filesystem caching.
- **Context** — all worker processes just after MPI initialization, before reading the mesh.
- **Setup** — after mesh input, matrix allocation and static setup, before the first pressure hierarchy build.
- **Step 1 and Last** — first and final steps including the pressure hierarchy and solution arrays, before writing that step's checkpoint. **Added** is Last minus Context. It estimates the incremental resident memory retained by the solver.
- **Basis** — aggregate proportional set size (PSS) from Linux `smaps_rollup` shares the cost of a shared page across its users. If unavailable on any rank, aggregate resident set size (RSS) can count shared pages repeatedly. A dash indicates missing data.
- **Peak sum and Max rank** — sum and maximum of individual rank peak RSS through final output. Their sum is a conservative sizing figure because peaks may occur at different times. The JSON also records these high-water marks at earlier stages. The snapshots do not measure a simultaneous peak PSS.

Memory collection synchronizes the ranks outside the setup and production timers. It adds elapsed time to the job. The default run skips these snapshots.

## Controls and output

- `ranks` or `--ranks` sets MPI processes. `MPIEXEC` changes the launcher executable. `MPIEXEC_FLAGS` supplies extra launcher options.
- `--steps N` forces N additional outer iterations. Otherwise the case controls stopping. With `fixed_iterations=false`, the solver checks flow, k and tau relative changes on full momentum updates from iteration 20 onward. A non-null `global_rtol` also checks both reassembled nonlinear residuals. Exit code 3 means the iteration cap was reached. A uniform initial flow can have almost zero initial continuity residual. Check `nonlinear_cont_abs` before interpreting a large normalized ratio.
- `pressure_rtol` and the BiCGStab control `scalar_rtol` are relative to the initial linear residual. True residuals are recomputed before relaxing or limiting the solution.
- `amg_rebuild_every` selects the numeric refresh interval, default 10. The first iteration builds the transfers. Iterations 11, 21 and so on update every level using the same transfers. Set the interval to 1 for a numeric refresh every iteration. The current Schur operator is assembled every iteration. The cached hierarchy only preconditions PCG.
- `amg_refresh_fine=true` updates the fine preconditioner matrix and smoothing weights between full numeric updates. Coarse matrices keep their previous values until the next scheduled update. Transfers are reused in both modes.
- `amg_sweeps` controls both pre- and post-smoothing. The default is two L1 Jacobi sweeps on each side with `amg_l1_omega=1`.
- Each run gets a new timestamped folder under `output`. It contains `launch.case`, `partitions.json`, live `history.jsonl`, `history.json`, `result.json` and `checkpoint.npz`. The last checkpoint is always written. `checkpoint_every`, `archive_checkpoints` and `vtu_every` control periodic output. VTU includes the BF3 centroid velocity. `--restart PATH` accepts an NPZ checkpoint in original mesh order, including one from a different rank count. Restart rebuilds AMG and resets residual normalization.
- `pipe50_diagnostics=true` needs section nodes, triangles, areas, axial coordinates, unit axis and diameter in the mesh. The solver reports axial wall friction and computes the pressure slope over 40–80% of the length, four pressure and wall friction intervals, and section flux errors at saved diagnostic steps.

## Distribution and limits

The launcher orients tetrahedra, validates boundary tags, computes exact nearest-wall distances, colors the free-node graph and partitions nodes by weighted recursive coordinate bisection. Each rank reads its own subset of incident cells. Elements crossing partitions are evaluated on each incident rank so each owner assembles complete rows. The reported interface overhead counts these extra cell evaluations. Mesh preprocessing and final NPZ/VTU writing use a single Python process and require host memory for the complete mesh. Use a shared output directory if running across nodes. Testing covered one CPU host.

Each worker uses the same interior moment formulas, FP32 BF3 wall volume kernels, FP64 wall laws, accumulation, k/tau transport and viscosity projection. Interior scatter slots, static operators and lumped mass are cached. The momentum predictor uses block Gauss–Seidel. Fixed scalar sweeps exchange interface data and combine residual and change diagnostics in one reduction per scalar. BiCGStab uses distributed matrix-vector products and global reductions. The driver currently supports one SIMPLE correction per outer iteration, the block momentum Schur approximation, and wall/inlet/outlet tags. Slip, thermal and generalized multiport configurations have separate solver paths in the project and are outside this implementation.

For pressure correction, B denotes the free-velocity divergence operator, Q the inverse of the symmetric part of each free nodal 3×3 momentum block, and C the PSPG pressure block. Each rank assembles owned rows of `C + B Q Bᵀ` with imported remote stencils. AMG uses parallel maximal-independent-set aggregation, smoothed interpolation with at most four entries per row, transpose restriction and distributed Galerkin products. The V-cycle exchanges ghost values on every distributed level in the chosen cycle precision. Only the terminal system of at most 80 unknowns is replicated for Cholesky. Full fields are gathered for requested output. The aggregation and precision differ from M5, so iteration counts and roundoff can differ.

## Verification

```bash
TEST_SWEEPS=1 NATIVE=1 bash mpi/build.sh
mpiexec -n 4 build/cpu_mpi/test_sweeps
mpiexec -n 4 build/cpu_mpi/test_amg
python3 mpi/verify.py --ranks 4
python3 mpi/verify.py --ranks 8
python3 mpi/verify.py --fgs --ranks 4 --pressure
```

The sweep test compares all flow blocks, wall loads, both scalar matrices and right-hand sides against native assembly. On AVX2 builds it also checks viscosity projection. Groups of nine distinct skew tetrahedra cover all four single-face orientations, interior cells, multi-wall cells and incomplete batches. Use both `TEST_SWEEPS=1` and `NATIVE=1` when testing AVX2. It also compares both orderings with an independent serial calculation, including fixed values and true scalar residuals. With `--pressure` the RANS test compares all five fields from the four optimized modes with the baseline at the same rank count. It also compares compact with narrower mixed interpolation at a tighter pressure tolerance. The AMG test exercises all five modes, compares current Schur products during fine and lagged refresh, verifies interpolation caps, checks zero right-hand sides, pressure ghost values and smoother actions against full CSR, and verifies transfer adjointness, Galerkin products, reuse, fine and full numeric refresh and true residuals for a known solution. It also exercises a rank with no rows. The RANS test compares all five fields against one rank, verifies refresh cadence, reads the output and repartitions a restart. The `--fgs` test bounds each colored field's relative L2 rank difference by the channel's outer tolerance of 0.001. It checks local repeatability at fixed ownership to 1e-12 with unequal k and τ sweep counts, independent momentum and AMG refresh intervals, and different diagnostic frequencies. The original tight test keeps its 1e-5 bound. To compare with an M5 channel checkpoint, use `--steps 60 --reference PATH` with the matching settings.

### AVX2 comparison on 115,200 tetrahedra

The same 48 × 20 × 20 channel partitions ran twice per executable in the order previous, AVX2, AVX2, previous. Both the [previous MPI worker](https://github.com/JD63021/NodalS/commit/c6e1b26dc7fcff46e6e6cd09032a4b90c2da7be9) and the new worker were built with GCC 14 and `NATIVE=1`. Each run used 12 fixed iterations, local forward sweeps, and a two-step momentum refresh. Times are mean milliseconds on pinned virtual CPUs. The wall column is part of momentum assembly. Production time includes the initial pressure hierarchy build and excludes one-time mesh packing, diagnostics and output.

| Ranks | Worker | BF3 + traction | k assembly | τ assembly | Projection | Production |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Previous | 94.64 | 79.13 | 87.70 | 49.02 | 514.86 |
| 1 | AVX2 | 40.66 | 20.70 | 20.71 | 4.71 | 277.92 |
| 4 | Previous | 50.14 | 40.19 | 47.74 | 21.07 | 281.73 |
| 4 | AVX2 | 16.52 | 11.11 | 11.51 | 2.57 | 143.18 |

Each one-rank run took 63 total pressure iterations and each four-rank run took 61 with no missed pressure tolerances. At fixed rank count the largest relative L2 field difference at step 12 was below 2e-14. Peak memory per rank increased from about 86 to 92 MiB with four ranks. The timings depend on CPU and host load.

With the same settings over 200 steps at four ranks, both workers first crossed the 0.001 field-change threshold on a full update at step 115. Both used 802 pressure iterations with zero misses. The largest relative L2 difference at step 200 was 1.86e-14 in pressure. With the tighter `channel.case` on this grid, the four-rank 12-step run met pressure and scalar tolerances and differed from the previous worker by at most 1.3e-8 in relative L2 across the five fields.

The oversubscribed 16-rank run checked numerical agreement only. With two-step momentum refresh both builds took 60 PCG iterations in 12 steps, with zero misses. The worst relative L2 difference at fixed ownership was 3.51e-15 in pressure.

### Earlier assembly check before vectorization

Two 12-step runs per setting used the same partitions on four pinned virtual CPUs. The order was previous, full, two-step, two-step, full, previous. The values below are mean milliseconds per iteration over the two runs. Each run used 61 pressure iterations. Host scheduling varies, so benchmark the target CPU separately.

| Local forward sweeps | Momentum assembly | k assembly | τ assembly | Total production |
| --- | ---: | ---: | ---: | ---: |
| [Previous](https://github.com/JD63021/NodalS/commit/e88d10daf117db9669e41f470f8dcd8047ae2e5e) | 224.72 | 52.99 | 63.78 | 462.97 |
| Shared, full refresh | 98.18 | 43.07 | 49.81 | 310.79 |
| Shared, two-step refresh | 89.50 | 45.83 | 50.90 | 298.51 |

The full-refresh code changes floating-point summation order, which can change AMG coarsening and pressure iteration counts. With four ranks and local sweeps, the earlier implementation, the shared assembly with full refresh and the two-step refresh all reached the 0.001 field-change threshold at step 115. In 200 fixed iterations the three runs took 805, 805 and 802 PCG iterations respectively with zero pressure misses. At step 200 the largest relative L2 field difference between the two new settings was 4.1e-7 in k. Pressure drop differed by about 0.18% at step 12 and less than 0.00001% at step 200. This test covers one channel and one partition.

### Earlier inexact comparison before shared assembly

On four pinned virtual CPUs, separate 60-step runs averaged 332.5 ms per iteration for the tight case, 294.8 ms for local forward sweeps and 298.9 ms for colored sweeps. Hardware availability varies on this host. These are production iteration timings, including AMG updates. In longer runs, the tight and local schemes first crossed the 0.001 field-change threshold at steps 102 and 115 respectively. Compare elapsed time to the same criterion on the target machine.

| Step | Local vs tight pressure drop difference | Velocity relative L2 | k relative L2 | τ relative L2 |
| ---: | ---: | ---: | ---: | ---: |
| 60 | +0.657% | 0.511% | 7.287% | 0.669% |
| 200 | +0.0045% | 0.0086% | 0.195% | 0.0125% |
| 300 | +0.0049% | 0.0086% | 0.195% | 0.0125% |

Both four-rank cases were restarted from their own step-200 checkpoints for 100 more steps. The small k discrepancy persisted. At step 300 the positivity floor was active for 197 local k candidates and 203 tight k candidates. The fixed-sweep residuals are measured before limiting. The runs used fixed step counts and do not establish physical accuracy.

At 12 steps, runs with 1, 2, 4, 8 and 16 ranks met the pressure target throughout. Changing from 1 to 16 ranks changed the worst field by 3.68% (k) for local sweeps and 0.0151% (pressure) for colored sweeps. The pressure hierarchy can change with partitioning even for colored sweeps. The 16-rank run was oversubscribed and was used for numerical checks only.

### Original tight case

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
