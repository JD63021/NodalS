# Optional BF3 FP32 contractions, single-GPU benchmark

Control is low-rank + stabilized moments with 27-point dynamic wall quadrature, all FP64. FP32 arm narrows only bubble-dependent dynamic Galerkin and bubble-bubble stabilized contractions, and bubble-dependent weighted stabilization moment reductions. FP32 local sums; cross stabilization formulas, D/G reconstruction, P1/P1 moments, geometry, quadrature state preparation (including tau_M/tau_C and bubble derivatives), low-rank transform, static diffusion, wall traction, global FP64 sparse assembly, all solution fields, turbulence and existing solver precision remain unchanged. No analytical quadrature variant, lagging, fast-math, distributed assembly or CPU wall assembly in GPU runs. Conversion of prepared FP64 data to FP32 may cost time; no guarantee of a CUDA speedup. No adaptive fallback on ill-conditioned cells; validate extreme aspect ratios separately. The editable case key `bf3_precision` is `fp64` by default; select `fp32` for an individual run. The benchmark intentionally overrides the setting for each arm, independently restarting the same checkpoint. It uses the original Sudo case (455030 cells) at iteration 400, two full RANS cycles, one SIMPLE correction each.

```
cd ~/Downloads
tar xzf NODALS_BF3_PRECISION_SERIAL.tar.gz
cd NODALS_BF3_PRECISION_SERIAL
CUDA_VISIBLE_DEVICES=0 bash BUILD_PRECISION.sh gpu
python BENCH_SUDO90_PRECISION.py --prepare
xdg-open cases/sudo90_precision_bench.case
python BENCH_SUDO90_PRECISION.py --device 0
python POST_PRECISION.py
```

Build audits all 225 element states in each variant and assembled native CPU/GPU matrices on three stretches. FP32 matrix screen 5e-5 relative block norm; control 3e-11. CPU tests passed: maximum element-block error 1.10232042215e-6, native FP32/FP64 assembled A difference <=1.8319701113e-7, D <=1.2249901803e-7, G <=5.5240865466e-8; B/C/RHS/wall unchanged in native test. Two-cycle 960-tet CPU restarted final relative L2 u 1.966e-8, p 2.704e-7, k 2.224e-8, tau 2.161e-8, nut 7.416e-9. CPU wall timing not separately measured. Logs in evidence_precision. The CPU legacy AMG backend differs from GPU PMIS. CUDA toolkit/device unavailable in creation environment; GPU build and benchmark are not tested. Two-cycle results do not establish long-run stability or suitability for extreme anisotropy or very high Re. For a standalone run use `CUDA_VISIBLE_DEVICES=0 python run_general.py cases/sudo90_precision_bench.case` with the edited case (choose a unique output and desired iteration count). The previous production and experimental solver directories are untouched.
