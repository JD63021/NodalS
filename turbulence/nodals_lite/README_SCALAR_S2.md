# S2 single-GPU viscosity projection benchmark

Both arms use the S1 direct FP64 k/tau assembly and identical full32 BF3 momentum. Only the viscosity projection changes. The new case switch is `"nut_projection": "baseline"` or `"dedicated"`. The benchmark forces the two respective values. It runs two independent nonlinear cycles from the same original DD6 Sudo iteration-400 checkpoint, exactly one SIMPLE correction each. It uses the existing serial global coupled momentum/PMIS pressure solver. The benchmark needs the original Sudo mesh and checkpoint locally in ~/Downloads/NODALS_DD6_BLOCK.

## Implementation
- Dedicated FP64 SST viscosity projection evaluates only the physical strain (direct P1/BF3 gradient reconstruction), interpolated k and tau, original floors, F2 and the original viscosity limiter. No F1, production, reaction, cross diffusion, advection, SUPG, vector basis construction, Hessians or scalar CSR allocation. Validates geometry, required coefficients and numerator; the unrelated reaction/source validation of the generic mode-2 path is not repeated in projection.
- Interior strain is constant and calculated once per element. Wall strain includes all BF3 faces and remains quadrature dependent. All dynamic quantities recomputed from current fields. Original 4/27 point quadrature and packed/dense distance layouts unchanged.
- First projection assembles lumped denominator as V_e/4 (both rules integrate N_i exactly), stores host copy per Native instance (8 bytes/node), reuses it on following calls. No persistent per-element storage. No CPU dynamic element integration, no lagging. Native numerator accumulation FP64; host division follows original workflow. The denominator cache assumes fixed mesh, as does the original solver. First projection includes denominator build and download; warm projection does not allocate or download denominator.
- No changes to S1 k/tau integration, BF3 momentum, wall law, scalar solver, quadrature or CUDA work distribution. No separate interior/wall projection kernels yet.

## GPU
```
CUDA_VISIBLE_DEVICES=0 bash BUILD_SCALAR_S2.sh gpu
python BENCH_SUDO90_SCALAR_S2.py --prepare
xdg-open cases/sudo90_scalar_s2_bench.case
python BENCH_SUDO90_SCALAR_S2.py --device 0
python POST_SCALAR_S2.py
```
Both arms use the same `full32_direct` library. Build also retains the earlier `full32` baseline library for the S1 runner. Internal projection audit compares both modes on CPU and requested backend. Timers nested: `nut_projection`, `nut_kernel`, `nut_alloc_upload`, `nut_download`. `nut_den_builds` and `nut_den_cache_hits` are counts, not durations. Compare warm cycle 2. GPU compilation/performance not tested in the build environment (no nvcc). Benchmark is not a convergence test.

## CPU evidence
```
bash BUILD_SCALAR_S2.sh cpu
python BENCH_SUDO90_SCALAR_S2.py --backend cpu --case cases/scalar_s2_cpu.case
```
72 multi-element states x 32 tets = 2304 evaluations, including shared-node accumulation, all 16 masks, BF3 on/off, three aspect ratios, all quadrature modes, packed and dense distance and three changing field states per Native instance. Maximum relative projected nut difference 3.951e-16, denominator error vs independent volume sum 4.329e-16. Cache count assertions passed. 960-tet restart: projection kernel 3.154 -> 0.435 ms; total projection 3.274 -> 0.621 ms. Full cycle 23.940 -> 22.770 ms (other timing fluctuations). Maximum final relative L2 difference 1.248e-9. Identical linear iteration counts. See evidence_s2 logs. Existing legacy CPU compiler warnings are present; no new compile errors. CPU uses legacy AMG. These timings do not predict GPU performance.
