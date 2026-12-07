# H452 — region-dependent full grad-div CPU controls

Two Re1M runs on the exact H450 2000-hex mesh, advective BF2, 3x3x3 quadrature, direct GP SST viscosity, unchanged PSPG and PCD. Both exited 0 and converged to the inherited nonlinear tolerance in 15 updates. B has no interior grad-div and tau_C+0.1 in 400 BF2 cells; C has no interior grad-div and 0.1 in BF2 cells. Both had 14 linear tolerance misses at cap 50; compare historical all-cell control (530 total iterations, 4 misses). B and C were run concurrently, so wall-clock timings are not isolated performance comparisons. No new GPU validation. The 0.1 remains empirical. No bent-pipe or high-Re validation of B/C.

New [pcd] keys `bf2_vms_graddiv_scale` and `bf2_graddiv_gamma` override the inherited `vms_graddiv_scale` and `graddiv_gamma` on cells with BF2 faces only; if omitted they inherit the global values. `graddiv_mode=full` uses full divergence; projected_dg0 also honors the gamma override but was not rerun in H452. PSPG tau_M unchanged. Frozen local Schur option remains separate and is off in B/C. C++ CPU source, case launcher, and independent axial force audit updated. Native GPU code not ported. Latest-run postprocessing prints both regional coefficients. Historical cases retain their old behavior by default.

Build: `g++ -O3 -std=c++17 -o pcd_export_fast source/pcd_export.cpp -lsuperlu`
Edit: `xdg-open cases/H452_RE1M_BF2_C.case` (or B).
Run: `python3 RUN_50D_FAST.py cases/H452_RE1M_BF2_C.case`
Post: `python3 POST_50D.py` (or pass specific run directory).

VALIDATION_H452.csv has actual physical, quarter, divergence and FGMRES metrics. New final field files, histories and force audits included; temporary exchange matrices/current checkpoint omitted. Historical control evidence is under verification/H452_previous_control. Earlier H451 frozen mode artifacts retained as reference, not used in these experiments.
