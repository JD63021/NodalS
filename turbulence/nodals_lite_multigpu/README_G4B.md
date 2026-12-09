# G4B — device-view static/BC operations, transitional hybrid

Baseline G4A preserved. Default old case behavior is unchanged. No change to FEM, SST, SIMPLE, pressure PCG, AMG, relaxation or limiter policy. CPU symbolic setup is permitted; fixed sorted row/column lists and CSR graphs may not mutate during a run.

- `g4b_backend=host`: G4A reference (set `nodal_block_backend=native` for both).
- `g4b_backend=static`: streamed static momentum addition and explicit molecular cross action in existing device assembly buffers, then original host restriction.
- `g4b_backend=flow`: same fused flow path as `native`, but leaves scalar BC on host; avoids transitional scalar round trip.
- `g4b_backend=bc`: standalone native numeric CSR restriction / full BC action using cached host symbolic graphs; transitional host transfers (use to isolate kernel).
- `g4b_backend=native`: static add in FlowSpace, plus fused A,D,G BC restriction directly from their device buffers in the production flow assembly; no re-upload of these full assembled matrices for BC. B is immutable and reduced on host; Bt and B xyz packing still on host. Scalar BC uses transitional bridge. Full and reduced matrices still download for Python residual and SIMPLE host ABI. Static coefficients and maps still upload per cycle, as do existing fields. G4B is **not** yet a resident loop, and speed can regress due to transfers. `audit_g4b=true` audits reduced graph/value equality and BC action against host reference. Static parity is tested separately on actual BF3 assembly, including rotated stretched tets.

Memory policy: no persistent device copies added. Static arrays stream in 262144-value chunks; cross CSR streams in 8192-row chunks (max chunk nnz sets allocation size). Fused reduction allocates one reduced numerical buffer at a time, with common free map/list and BC vector. CPU symbolic graphs cached; B/D graph shared in standalone route. All peak measurements tracked; actual driver overhead not tracked. Static streaming scratch and reduced matrix workspace can increase peak, and cached host graphs can increase host RSS; measure. H2D/D2H stats are explicit G4B bridge payload bytes, not total solver traffic. `flow_assembly` includes fused static and flow BC subphases; do not add overlapping subphase timers. Diagnostic assembly still executes static addition, no fused BC; it is separate from per-cycle production counters.

GPU dependency is vendored from exact pinned commit, unchanged from G4A. Build runs bundled operator checks. CPU build and CPU two-cycle G4A vs G4B comparison passed; CUDA compile/run unverified in development environment.

```
bash BUILD.sh gpu
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4B_COMPARE.py --rings 2 4 --audit
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4B_COMPARE.py --rings 8 16
python POST_SCALE.py
```

Use `--variant static`, `--variant bc` or `--variant flow` to isolate contributions. Compare uses G4A native inversion in both versions, prints controlled host RSS and GPU tracked peak, k/tau iteration counts and true residuals. Strict parity review is intentionally retained (pressure relative L2 <1e-6, other fields <1e-8, counts same). Different inexact scalar stopping iteration or GPU atomic sum order can lead to a REVIEW; inspect, do not silently accept. Two cycles only, not physical convergence. Separate `--audit` runs from performance results. `cases/g4b_rotated.case` is editable; `RUN.sh` and `POST.py` unchanged. G4C should unify device ownership between FlowSpace and SIMPLE, move residual scaling to device, eliminate full/reduced downloads and G4A host bridge, and keep static graphs/coefficients resident only where memory budget allows. Recompute cross action from elements or shared graph storage if static values too large. G4D scalar assembly/solve resident.
