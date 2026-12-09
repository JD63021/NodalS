# Single-GPU BF3 low-rank assembly experiment

Original DD6_BLOCK dynamic momentum assembly vs new low-rank factorization, only full coupled velocity and optimized variant 1. The two binaries have identical compiler settings except -DNODALS_BF3_LR. The new wall path computes the 27 quadrature states in parallel within one CUDA block, integrates in the augmented 12+nf primitive space using moments for P1-P1 and scalar/vector contractions for face bubbles, then performs T^T A T, D T, T^T G. All face masks 1..15 supported. No change to static 36-point diffusion/B/G assembly, wall traction, scalar SST kernels, interior P1 kernel, stabilization, or floating point precision. No lagged operator or CPU wall-element assembly on GPU backend. No persistent per-cell extra global storage; per-block shared workspace increases. Actual occupancy/spills and speed require CUDA build/hardware; build prints ptxas reports. CPU microbenchmark is not a GPU speed prediction.

## Workstation
```
cd ~/Downloads
tar xzf NODALS_BF3_LR_SERIAL.tar.gz
cd NODALS_BF3_LR_SERIAL
CUDA_VISIBLE_DEVICES=0 bash BUILD_LR.sh gpu
python BENCH_SUDO90_LR.py --prepare
xdg-open cases/sudo90_lr_bench.case
python BENCH_SUDO90_LR.py --device 0
python POST_LR.py
```
Both arms restart from the original DD6_BLOCK Sudo iteration 400 (455030 tets) with grad-div 1, SUPG 1, PSPG 1, no extra VMS terms. Exact effective case and physics are read from case.json/checkpoint, not regenerated. Both arms run two RANS cycles with one SIMPLE each. One visible GPU, global coupled MCGS and global PMIS-AMG; this is the earlier single-device SIMPLE implementation, not the two-subdomain Schwarz schedule. Host CSR orchestration/Schur preparation remains as in the serial solver. Benchmark is only ON/OFF within this single-device path, not a comparison of serial versus DD6. Final checkpoint/VTU labeled source iteration+2. History uses local cycle count. No monitor for two-cycle timing. The original run remains untouched. Build performs native matrix/RHS/wall-state audit; no separate smoke command. If original run relocated use --prepare --run /absolute/run/path. Do not concurrently run other GPU jobs for timing. Output includes separate wall and bulk kernel time, allocation, download, static setup, Schur, SIMPLE, scalar and full iteration. Diagnostics separately timed.

CPU evidence: 225 element states, all 15 nonempty wall masks, stretched tets, separate stabilization switches; max block relative 2.4061e-15; native ABI max 3.775e-16. Restart two-arm 960 tet CPU test: second cycle assembly 24.262/11.428 ms, full iteration 43.416/32.016 ms; max final field relative 2.5544e-8. Legacy CPU AMG, not PMIS. No CUDA compiler available in creation environment. Original 455k checkpoint and mesh must exist on workstation. No GPU timing/convergence claim.
