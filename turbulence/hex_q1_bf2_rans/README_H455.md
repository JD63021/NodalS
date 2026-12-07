# H455 CPU momentum preconditioner controls

Physical system is unchanged from H454, BF2 integrated wall flux, full grad-div 0.1 on wall cells only, advective convection in the validated case, deviatoric weak diffusion with direct GP viscosity, PSPG, k-tau SST. All 9 exported matrices A/B/G/D/C/M/K/F/R match the H453 initial rotated matrix values exactly when building the auxiliary matrix (physical_matrix_parity.json).

`momentum_precond` selects `scalar_true`, `block_true`, `q1_laplace`, or `bf2_laplace`. `momentum_damping=0.2` and `momentum_pairs=2` are the tested robust controls. `pcd_inner_rtol=0.1` and cap 100 retain H454's inner FGMRES(A) and PCG+AMG(Mp,Kp,S0). Outer FGMRES cap 50 rtol .01. Every inner momentum matvec is true A; fixed pairs use the chosen auxiliary Pmom. Global Schur remains C+B diag(A)^-1 G, including velocity correction, even for block_true. No rotation matrix, whitening, or change to the physical formulation. If an old case uses nodal_block_pcd=true, use the explicit H455 momentum_precond instead; its old simultaneous block Schur path is not carried forward here.

- block_true: colour nodes using consistent Q1 mass adjacency (same graph as actual momentum for the tested frozen rotated system); 8 colours. Coupled 3x3 blocks, actual nonsymmetric diagonal block, no symmetrization. CPU triangular sparse LU of the block forward/backward triangular operators implements the block sweep. GPU implementation should invert/factor each 3x3 block once per frozen system and update all 3 components together per colour, with no CPU triangular factorization. Not GPU tested.
- q1_laplace: three copies of F+R (projected viscosity, Q1 trial/test, BF2-corrected wind); no outlet mask in momentum; omits wall drag, BF2 trial/test, grad-div, and viscous inlet terms. It is a deliberately crude control.
- bf2_laplace: auxiliary matrix Aaux assembled in the true enriched basis, full vector Laplacian with direct GP viscosity when enabled, advective transport, positive inflow mass and original tangential wall drag. Omits grad-div, deviatoric cross terms and inlet viscous Nitsche terms. True matrix untouched. Assembly is an extra CPU loop and not yet optimized; persistent GPU assembly not implemented.

Tests: `frozen_initial.log`, `frozen_axis.log`, `frozen_developed.log`, `frozen_aux.log` are independent momentum FGMRES tests at rtol .1, cap100, three RHS (physical, seeded random, pressure-gradient); compare residuals, not only iteration counts. `aux_monolithic_initial.log` is one full frozen PCD update with BF2 Laplacian. `aux_frozen.log` is a one-update direct LU diagnostic, expected exit 2 due deliberately truncated outer max; not a converged RANS test. The 3-component block smoother's physical residual test is rotation invariant (18 iterations for both meshes at .2). Scalar diagonal global Schur is still orientation dependent, and not all nested momentum solves meet tolerance.

Build and run (editable, no rotation frame):
```
g++ -O3 -std=c++17 -o pcd_export_fast source/pcd_export.cpp -lsuperlu
xdg-open cases/H455_rotated_block.case
python3 RUN_50D_FAST.py cases/H455_rotated_block.case
python3 POST_LATEST_GENERAL.py
```
Frozen reproductions:
```
python3 TEST_H455_MOMENTUM.py evidence_frozen/axis_initial
python3 TEST_H455_MOMENTUM.py evidence_frozen/rotated_developed
python3 TEST_H455_MOMENTUM.py results_h447/H455_aux_frozen_*/exchange
```
All full RANS results remain straight-pipe only; no bend qualification. The latest postprocessor provides final rotated regression Darcy errors, actual physical boundary flux/divergence and nested FGMRES/AMG work. New runs additionally store straight-pipe Darcy history every 10 updates, quarters every 100 and final; original in-progress run was launched before this history feature.

Completed coupled rotated run: PASS at 15 outer updates, 734 global FGMRES iterations (12 outer tolerance misses); 56,361 inner A iterations / 734 calls, 398 misses. 112,722 MCGS pairs, 1,803,552 colour stages. All Mp/Kp/S0 PCG calls meet .1. Q4 wall +0.88481%, fitted pressure slope +0.06541%, div RMS .00371450, max absolute face-mean normal 2.969e-17. No frame. CPU runtime ~300 s, concurrent tests during early run; operation counts preferable for comparison. Aux variants not fully coupled-RANS qualified. Current history contains final physical result only; new driver has per-10 rotated history output. See block_post.log and run-specific history.json.
