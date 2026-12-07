H493: independent SUPG continuation experiment (H492 baseline untouched).
Extract into ~/Downloads/NODALS_HEX_BF2_H468_MINIMAL.
Run bash BUILD_H493.sh (host driver only), python3 PREPARE_H493.py.
Edit cases/H493_CHOI180_SUPG_SCHEDULE.case; set supg_tau_schedule to five
nonnegative values, first exactly 1. The remaining defaults are examples.
Run python3 RUN_H493.py cases/H493_CHOI180_SUPG_SCHEDULE.case.
LIVE_H493.py and POST_H493.py use the existing .venv_post environment.
Exactly 25 updates per stage, fixed PSPG, checkpoints at 0/25/50/75/100/125.
Transitions reassemble the momentum operators in-process with updated SUPG;
fields and native hierarchy infrastructure are retained, normal numerical
refresh still applies. Residuals at stage ends are under that stage's scale;
switch diagnostics show the new momentum/continuity residual at the same field.
Residual normalization is unchanged throughout. H44_COUPLED NOT_CONVERGED
(exit 2) at iteration 125 means the experiment completed without meeting the
final 1e-3 tolerance; it is not a failure to complete all five stages. Numerical
breakdown at smaller SUPG can stop the experiment; no clipping or automatic
rescue is added. The postprocessor uses all completed stages and Choi data only.
Test: host driver compiled; 64-cell square duct, 125 updates with scales
1,.9,.8,.7,.6, all four switches and five end checkpoints completed, 1088
FGMRES iterations, zero inner misses, final outer tolerance not met.
43,200-cell Choi CUDA execution and chosen schedule not tested here.
