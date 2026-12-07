H483: Enayet fixed-iteration convergence, skew convection, momentum tau scale
Prerequisite: successful H481/H482 installation and H479/H478 backends.
Build: CUDA_ARCH=sm_86 bash BUILD_H483.sh cuda
Run: python3 RUN_H483.py cases/H483_ENAYET_Y50_OMEGA.case
Post: .venv_post/bin/python POST_H483.py OMEGA
TAU variant included. Start fresh; do not mix convergence histories with advective runs.
Both default to full SUPG/PSPG scale 1, skew convection, 1/7 power-law inlet, 27 points,
200 outer updates, outer_rtol 1e-8, force_outer_iterations true and checkpoint_interval 25.
linear_rtol and scalar_rtol retained at 0.1 (inexact linear solves). Exit 2 means final
strict outer tolerance not attained; saved results still usable. The run stops at cap,
or sooner on a real error, not on residual acceptance when force_outer_iterations=true.
tau_scale multiplies SUPG (A,G) only; pspg_tau_scale independently multiplies PSPG (D,C).
Both default to 1.0. SUPG scale may be zero; PSPG scale must be positive.
Base tau_M and tau_C, explicit grad-div, scalar stabilization and PCD auxiliary operator
are unchanged. No silent clipping or flooring of A diagonal. The H479 FP32 fallback is retained.
This split-scale revision is source-only and has not been compiled or run, as requested.
Previous coupled-scale test results do not qualify this independent-scale version.
Native CSV physical_history.csv records all completed iteration states. The integrated wall
traction magnitude is a sum of magnitudes, not magnitude of the vector sum. Mean Cf is
2*area-mean kinematic shear / Ub^2, not a straight-pipe Darcy factor. Pressure is kinematic
inlet-minus-outlet, not a total-pressure loss. The OpenFOAM reference is not asserted to
be measurement-station matched. Live GUI starts separately via .venv_post if present;
Tk GUI needs working display and Tk (Ubuntu python3-tk). To reopen: .venv_post/bin/python
LIVE_H483.py /path/to/run . Closing the GUI does not terminate the solver. Use --save for PNG.
Every checkpoint includes FLOW_VERTEX.vtu (Q1 vertex output, not BF2 interior correction).
The existing H482 geometry and profile postprocessor is reused.
