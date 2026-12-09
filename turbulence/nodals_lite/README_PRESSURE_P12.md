# NodalS-lite pressure setup P1/P2 benchmark

Experimental standalone clone of the split-wall single-GPU solver. No changes to
CUDA kernels, precision, physical operator, quadrature, AMG10 or scalar solvers.
P1 caches reduced A/D/G CSR topology (D shares the fixed B graph), reduced static
B and B transpose, and packed B components. It still computes all dynamic values
and both boundary actions in the original summation order each iteration. The
fixed mesh and DOF maps must remain unchanged. P2 caches 9 int32 CSR positions
per free velocity node and checks each position's current row/column before
extracting the updated 3x3 block and diagonal. Neither caches an inverse or Schur
numerical values. P2 alone does not retain another full reduced A graph.

From module directory, reuse the exact already-built wall-profile libraries:

    bash BUILD_PRESSURE_P12.sh gpu "$HOME/Downloads/NODALS_WALL_PROFILE_SERIAL"

Only libhostcsr.so is rebuilt. Alternatively use `bash BUILD_PRESSURE_P12.sh gpu`
for a fresh complete build; `cpu` builds the CPU regression. Use the standard
Sudo it400 checkpoint and exact mesh through:

    python BENCH_SUDO90_PRESSURE_P12.py --prepare
    xdg-open cases/sudo90_pressure_p12_bench.case
    python BENCH_SUDO90_PRESSURE_P12.py --device 0
    python POST_PRESSURE_P12.py

Four independent arms: baseline, P1, P2, both. Two full RANS cycles, one SIMPLE
correction each, same checkpoint; compare warm cycle 2 (AMG reused in all arms).
The postprocessor reports preparation substage times, cache builds/hits,
retained cache bytes, host peak RSS, tracked device peak and final field errors.
P1 caches five items; second cycle should show five hits, no builds. P2 builds
once and hits once. Host cache memory is distinct from GPU tracked allocations.

Optional detailed parity check (reference computations included in timings):
`python BENCH_SUDO90_PRESSURE_P12.py --device 0 --audit`.
CPU regression uses legacy AMG and the native CPU inverse and direct Schur:
`python BENCH_SUDO90_PRESSURE_P12.py --backend cpu --case cases/wall_profile_cpu.case`.

CPU unit audit: six changing coefficient and boundary states including changing
explicit zeros, exact reduced entries/actions and nodal blocks; changed source
CSR topology rejected. Both timed and audited 960-tet two-cycle tests gave zero
relative L2 difference for every final field. CUDA results and realistic-scale
host memory/performance not yet measured. CPU timings are short and noisy; do
not infer a GPU speedup from them. No production or multi-GPU branch changed.
