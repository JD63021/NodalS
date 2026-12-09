# S1 single-GPU scalar assembly experiment

Compare baseline scalar k/tau assembly with direct physical velocity reconstruction and element-constant hoisting. Both arms use the identical full32 BF3 momentum implementation from the previous benchmark. No change to scalar FP64, SST formulas, quadrature, wall law, scalar solver, viscosity projection, or thread distribution. No reuse of stale gradients across passes or iterations: each scalar assembly uses its current fields. Direct path only selected for scalar modes 0 and 1. Modes 2 and 3 use original source. Each wall bubble amplitude is computed once per element; the P1 velocity gradient, grad k, grad tau and grad N dot grad N are constant. P1 strain/divergence and production invariant are hoisted; BF3 strain and divergence vary by quadrature point. All geometry remains FP64. No additional persistent per-element caches.

## GPU run
```
CUDA_VISIBLE_DEVICES=0 bash BUILD_SCALAR_S1.sh gpu
python BENCH_SUDO90_SCALAR_S1.py --prepare
xdg-open cases/sudo90_scalar_s1_bench.case
python BENCH_SUDO90_SCALAR_S1.py --device 0
python POST_SCALAR_S1.py
```
The runner takes the original Sudo DD6 checkpoint at it400, prepares an editable case and starts both arms independently. Requires the original mesh/checkpoint in ~/Downloads/NODALS_DD6_BLOCK. Each arm performs exactly two outer iterations with one SIMPLE correction. Uses existing serial global AMG (not distributed Schwarz). Internal audit in build checks both arms against CPU references. Compare warm second cycle, not convergence. Timing includes new per-scalar allocation+upload, kernel (including status copy), and download subtimers; these are nested in scalar assembly or nut projection totals. Both arms use the same timing instrumentation. Timing changes for unchanged projection/other stages are not attributed to this patch. GPU compilation and performance not tested in the build environment.

## CPU reproduction
```
bash BUILD_SCALAR_S1.sh cpu
python BENCH_SUDO90_SCALAR_S1.py --backend cpu --case cases/scalar_s1_cpu.case
```
Original test: 54 multi-element test states x16 wall masks =864 element states; max relative matrix/RHS/projection difference 5.224e-16. 960-tet restart max field difference 1.698e-8. Warm scalar assembly 7.718 ms -> 2.574 ms. CPU test uses legacy AMG. See evidence_scalar logs. Existing compiler warnings in legacy G4B/G4C and reduction code were present; build completed. No nvcc available in this environment.

Dedicated viscosity projection (S2), separate interior/wall kernels and cooperative CUDA mapping (S3), further coefficient/moment changes and mixed precision for scalar assembly deliberately deferred.
