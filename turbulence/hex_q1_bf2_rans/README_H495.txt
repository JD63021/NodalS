H495: Kim-like Sudo 90-degree bend, OpenFOAM Foundation 12

Unpack in ~/Downloads/NODALS_HEX_BF2_H468_MINIMAL. Existing H494/NodalS runs are untouched.
.venv_post/bin/python PREPARE_H495_OF12.py --model RNG --ranks 16 --iterations 500 --write-interval 50
bash RUN_H495_OF12.sh
.venv_post/bin/python LIVE_H495_OF12.py
bash POST_H495_OF12.sh

Defaults: 152064 hexes, 528 cross-section cells (12x12 core, 48 circumferential, 8 radial rings), 48 upstream, 90 bend, 150 downstream axial cells. D=Ub=1, Re=60000, Rc=2D, 20D upstream, 50D downstream, nominal centroid y+30. 1-degree bend stations, exact integer-D downstream stations. The grid is newly generated, not Kim's original grid.
Inlet: full-radius extension of Zagarola-Smits power-law exponent 0.137, normalized by actual quadrature area/flux. Zagarola & Smits, JFM 373 (1998), Eq.46: U+=8.70(y+)^0.137 in the stated overlap region. This extension is an explicit modeling assumption; Kim et al. (2014), DOI 10.1080/19942060.2014.11015509, do not supply a full-radius inlet formula, exact mesh, convection scheme or wall-function implementation. The 1997 PRL paper is their bibliographic Zagarola-Smits reference. Do not describe as exact replication. Alternative --inlet power retains 1/7; --power-exponent changes zs_power only.
Keep the existing H494 Spalding, kqRWallFunction, epsilonWallFunction, inlet I=5%, l=0.07D, SIMPLEC, relaxation and linear solver settings. gradSchemes default Gauss linear (unlimited); corrected laplacian and snGrad; bounded Gauss linear momentum, bounded Gauss linearUpwind grad(k) and grad(epsilon). Bounded prefix does not limit the central scheme. If unstable, create a fresh case with --momentum linearUpwind; this changes only momentum convection, not the gradient or scalar schemes. No automatic fallback or forced clipping is added. --model SST is also supported if needed.

Post compares actual data on independent grids, no reconstruction of missing history. Includes H494 1.505M SST/RNG, H487/H488 coarse OF, H485/H489 hex and archived tet results, Sudo and published Kim normalized curve; no unverified Kim absolute amplitude. The 50D normalized plot only draws curves over their available extents. Main intensity plots and matched fits use the original 1,2,5,10D convention. No original experimental data beyond archived digitization supplied.

Validation: generated full default 152064-cell mesh, checked six face incidences per cell, face orientations and sampled Jacobians; area=flux=0.7831571533203096. Tested postprocessor on synthetic fields with beta=0.2 (recovered beta=0.2); synthetic outputs not bundled. Python syntax and shell syntax checked. OpenFOAM runtime unavailable locally; no actual CFD calculation or checkMesh performed in this environment. Actual checkMesh is called by the run script. Check convergence, boundedness and final profiles before interpreting results.
