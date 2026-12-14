# T1 constant heat flux, steady laminar pipe

Additive standalone solver. No edits to L03 or existing SST source. Reuses latest completed converged L03 checkpoint (or specify exact flow_run), and original extruded mesh section metadata. No solid, no buoyancy, constant properties. T1 is a host SciPy P1 assembler and sparse LU reference; optional gpu_bicgstab uses existing compiled CUDA library for the linear solve only. No native thermal assembly yet. The scalar is sensible excess temperature theta=T-Tin. Default conservative transport, weak outlet advection, strong zero inlet theta, uniform inward wall heat flux, natural zero outlet conduction. Four-point quadrature, SUPG with vertex-permutation invariant metric. Strong residual includes div(u)*theta in conservative mode. The advective alternative is available for comparing effects of discrete mass defects, not preferred for conservation. Both variants neglect second derivatives of affine P1 theta in the interior SUPG residual. Reaction energy audit uses the assembled inlet Dirichlet reaction; independent face-gradient energy audit can differ owing to P1 flux recovery. Nu uses exact P1 product integration for velocity-weighted section temperature and edge-length-weighted wall temperature. Compare 30–40D, not inlet or outlet. The analytical solution assumes fully developed flow in a circular pipe and negligible axial conduction; polygonal geometry is approximate.

Run from turbulence/nodals_lite:

    xdg-open cases/thermal_T1_pipe50.case
    OPENBLAS_NUM_THREADS=1 python run_temperature.py cases/thermal_T1_pipe50.case
    python POST_TEMPERATURE.py cases/thermal_T1_pipe50.case --plot

Outputs include thermal.vtu, section CSV, temperature.npz, case and result JSON. No live iterative flow monitor needed for a one-shot linear temperature solve. The optional GPU solve has not been run in the preparation environment.

Preparation test: 69120-tet mesh, interpolated flux-normalized analytical parabolic velocity (not the actual computed L03 flow); Nu=4.366076965 vs 4.363636364, error +0.05593%, algebraic linear residual 3.17e-14, discrete energy imbalance ~1e-13%. Small minimum theta undershoot near the inlet (~-0.0092 K); SUPG is not a positivity-preserving scheme. Production numerical flow results remain to be checked.
