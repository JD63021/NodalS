H494 OpenFOAM Foundation 12 refined Sudo 90 degree benchmark.
Unpack into NODALS_HEX_BF2_H468_MINIMAL. Existing solver untouched.
Use .venv_post/bin/python PREPARE_H494_OF12.py (defaults 16 ranks, 500 iterations,
write every 50, SST, analytical 1/7 power inlet, nominal wall-centroid y+=30).
All mesh geometry generated on the workstation. 1,505,280 cells, 1,540,267 points,
4,550,272 faces. D=Ub=1, Re=60,000, Rc/D=2, lead=20D, outlet=15D.
128 circumference, 32x32 square core, 16 O-grid rings. 100/240/150 streamwise layers.
Old H485 wall polygon refined to 128 sides (area changes ~0.6%); nominal y+ reduced
from 50 to 30 for normal refinement. Analytical power profile is integrated using
4x4 face quadrature then normalized to prescribed bulk velocity. It is not the
H486 developed profile or the older P1 triangular interpolation. Optional
--inlet mapped_p1 uses the archived original triangular P1 field with zero extension
outside the old polygon, then renormalizes. --model RNG chooses RNG k-epsilon,
with nominal epsilon=0.09*k*omega as H488. It creates a new case, not overwrite.
Default settings preserve H487 steady SIMPLEC, bounded linearUpwindV, Spalding.
Use bash RUN_H494_OF12.sh; separate GUI .venv_post/bin/python LIVE_H494_OF12.py.
Use bash POST_H494_OF12.sh [time]. For alternate cases set H494_LATEST_RUN.txt or
pass explicit directory to Python postprocessing after reconstruction.
Postprocessor uses ordered global face labels from mesh generator and validates
against actual owner/neighbour. Computes area-averaged squared transverse velocity
on exact section faces, using linear interpolation between cell volume centroids;
comparison with FEM uses exact Q1 section quadrature and the actual saved fields.
Selects latest completed nonzero checkpoints in H485 omega, H485 tau, H486 developed
tau, H489 refined tau. Optional --nodals-run PATH (repeatable) and --tet-dir PATH
on Python postprocessor. Missing overlays listed explicitly; no invented curves.
Kim normalized RNG curve only; Kim absolute swirl amplitude not verified. Archived
velocity profiles from Kim's standard k-epsilon are separate. Sudo absolute data
are approximate digitizations. Earlier 37k OF cases used a developed inlet; curves
labeled accordingly. This is not an exact single-variable mesh convergence study.
Tests: generated full-size mesh, positive sampled Jacobians, section flux, full
owner/neighbour incidence and exact face mapping; synthetic 37k postprocessing
recovered beta=0.2 to ~1e-7. No OpenFOAM executable in build environment; actual
checkMesh and parallel solve must be executed on workstation. Allow multiple GB
of disk for decomposed mesh and 10 saved times; mesh alone ~324 MiB ASCII.
