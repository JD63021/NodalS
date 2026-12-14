# L03 combined laminar optimization

Apply in the existing NodalS_LITE_THERMAL/turbulence/nodals_lite directory after L01. No changes to native C++ or CUDA, existing SST paths, or mesh generation. Old cases retain the unoptimized assembly unless the new options are explicitly selected.

The new case uses the already generated 69,120-tet pipe at Re=200. All optimizations are selected together: optimized four-point stabilization, fast_interior=2 (integrated P1 moments), static molecular and divergence cache, P1/P2 pressure caches, 4 momentum sweeps, pressure relaxation 0.3. Other solver settings are inherited from the successful L02 case. BF3, wall traction and turbulence are disabled as before.

The initial one-time audit compares the assembled A/B/D/G/C matrices to the generic four-point implementation (not the old 27-point quadrature). It records the relative Frobenius differences and absolute RHS difference in assembly_audit.json. It stops on mismatch above 1e-10. This check is controlled by audit_fast_assembly and audit_fast_tolerance in the editable case. It is outside the per-cycle timings. A new numerical integration rule can change the converged solution slightly relative to L02 even if this audit passes.

The existing RUN_LAMINAR.sh can reuse the already compiled full32 and SIMPLE libraries. No separate smoke run or rebuild is requested. Run, monitor and postprocess:

    xdg-open cases/laminar_L03_fast_69k.case
    CUDA_VISIBLE_DEVICES=0 bash RUN_LAMINAR.sh cases/laminar_L03_fast_69k.case
    python MONITOR_LAMINAR.py cases/laminar_L03_fast_69k.case
    python POST_LAMINAR.py cases/laminar_L03_fast_69k.case

Reference L02 at iteration 125: dP=0.008561229 Pa, whole pressure error -0.906%, developed slope error -0.363%, profile L2 1.349%, flux error -8.194e-7%, mom 3.701e-6, cont 1.801e-6, warm cycle about 0.55 s. Compare physical quantities, residuals and total time to a comparable residual, not just per-iteration timing. POST_LAMINAR prints the last 30 warm cycle timings and the cache counters even on interrupted runs. Timing subgroups overlap and should not be summed.

If the optimized case diverges with successful matrix parity, keep the optimized assembly and caches but restore pressure_relaxation=0.15 and momentum_sweeps=20 for the first fallback. If it converges, keep the combined settings. No changes to the baseline L01/L02 case files.

Preparation validation: Python syntax and case configuration checked; native CUDA execution and matrix parity must be checked on the user's workstation. No GPU timing or convergence result is claimed before that run.
