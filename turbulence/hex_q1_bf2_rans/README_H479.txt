H479: FP32 preconditioner arithmetic, FP64 physical system and FGMRES.
Requires the installed and built H478 patch. Only the PCD library is rebuilt;
RUN_H479 reuses the H478 driver and the H478 volume/aux/wall/scalar libraries.

Controls (in [pcd]):
  fp32_momentum = true   # FP32 node-block MCGS (FP64 block inversion then cast)
  fp32_amg = true        # FP32 AMG smoothing, SpMV, restriction/prolongation
Both switches are independent. Coarse Cholesky and triangular solve, Galerkin
refresh, Schur PCG residuals/inner products, PCD coupling, physical matrices,
outer FGMRES and scalar solver remain FP64. FP32 matrix/work-vector mirrors
reuse the original CSR indices and are refreshed numerically, not rebuilt.
Additional memory: about 4.93 MiB on the 2000-hex reference mesh, because FP64
operators are retained. FP32 range checks on matrix refresh disable both FP32
paths if a cast is unsafe. A detected FGMRES/Schur-PCG numerical breakdown
retries that linear solve from its initial iterate in FP64, disabling FP32
for the remainder of the session. Normal inexact iteration-cap misses retain
the existing acceptance behavior; they do not force a retry. The retry logic
has not been exercised by a naturally failing case. Work counters after a
retry describe the accepted FP64 solve; FP32-specific counters include work
attempted before fallback. No changes to quadrature, physical operator, SUPG,
PSPG, SST, nonlinear tolerances or checkpoint format.

Verification (host-emulation only; no NVCC/GPU available in this environment):
Straight/rotated/curved 3-update cases: 9/9 monolithic solves met tolerance,
FGMRES counts [21,14,14], [6,5,5], [3,5,5]; no FP32 fallbacks.
Long straight run: 17 completed monolithic solves, 395 total FGMRES, no misses
or fallbacks; timeout during nonlinear assembly following solve 17.
Independent continuation from its iteration-10 checkpoint reached PASS at
iteration 24 (14 updates, 352 FGMRES, no misses or fallbacks); hierarchy is
rebuilt at restart, so this is not an uninterrupted full run. Q4 wall -0.21%,
pressure slope -2.28%. Native PCD allocations unchanged after initialization.
Raw evidence logs included. CUDA performance and high-Re qualification pending.

Install: tar -xzf patch in H468 working directory, CUDA_ARCH=sm_86 bash BUILD_H479.sh cuda
Run: python3 RUN_H479.py cases/H479_RE1M_B_TIMED.case
Post: python3 POST_H479.py
Optional FP64 control case H479_RE1M_B_FP64_TIMED.case uses the same library
with both precision switches off. H479_PRECISION and H479_REFRESH diagnostics
track active paths, FP32 work, mirror construction/refresh and fallback counts.
Timings in timings_h479.json; inclusive timings overlap.
