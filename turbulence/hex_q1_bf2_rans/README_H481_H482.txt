H481 + H482 — Enayet Re43000, 90-degree bend with exact 75-degree comparison plane
================================================================================
Additive patch for NODALS_HEX_BF2_H468_MINIMAL with successful H479 installed.
No change to the H479 PCD, H478 volume or H478 scalar libraries; only new driver,
wall and pressure-auxiliary libraries are built. No GPU execution here.

Install in the existing solver root, then CUDA_ARCH=sm_86 bash BUILD_H481.sh cuda.
Full runs: python3 RUN_H481.py cases/H482_ENAYET_Y50_OMEGA.case
           python3 RUN_H481.py cases/H482_ENAYET_Y50_TAU.case
Post: python3 POST_H482.py (latest Enayet run) or pass explicit result directory.
The case is editable. Both cases use max_outer=500, existing outer convergence
criterion, checkpoint every 10, uniform 27-point volume integration, full SUPG,
BF2 integrated normal correction, persistent H479 PCD and FP32 preconditioning
with its existing FP64 fallback. H481_RE1M_REGRESSION.case is a full optional
uniform-inlet straight-pipe regression; use POST_H479.py with its explicit run path.

Inlet: analytic 1/7-power shape at the same 3x3 face quadrature used by all
inlet physical momentum RHS/matrix, continuity RHS, turbulent Nitsche RHS and
PCD Robin assembly. Numerical flux normalization to Ub * actual projected
inlet area. This is not the old tet nodal P1 interpolation of the profile.
Turbulence intensity 0.05, length scale 0.07 m, Ub=1.000008, nu=2.3256e-5.
Initial field is a unit-bulk plug aligned with the local bend tangent, not a
computed fully developed inlet precursor. Editable H481 inlet controls.

Geometry: BF2 face moments unchanged. Planar wall faces preserve the original
2x2 wall quadrature and centroid Spalding model. Warped quads use 3x3 integration
of the pointwise local tangential projector on the existing nodal Q1 wall trace;
centroid wall sample uses the mapped face-center normal and projected distance.
SST distance is minimum over planar faces or a tolerance-controlled tessellation
of bilinear warped faces, queried via a BVH. Tessellation Hausdorff error bounded
by ||x0-x1+x2-x3||/(4 n^2). The generated Enayet swept mesh actually has planar
wall quads, so wall-distance tessellation is exact there. This is not the prior
tet adaptive ray-integrated Spalding/omega sampling. The hex wall model uses
centroid sampling; comparisons are physical validation, not identical models.

Mesh: 36960 hexes, 39263 nodes, 48 uniform circumferential divisions, 12x12
square core, 8 radial bands, 10/30/30 axial divisions (up/bend/down), 5D/15D
straight lead/tail. The radial grading is mild because y50 requires first band
thickness about 0.04484 D at Re43000. Stronger stretching is axial. Mesh reader,
positive sampled Jacobians and BF2 basis integrated wall-flux checked. Exact
75-degree station at index 35 (zero-based), z=0 mirror symmetry. Gmsh 2.2 ASCII.
MAKE_H482_ENAYET.py reproduces mesh and metadata; no mesh generator required to
run. The metadata .npz must accompany the mesh for the postprocessor.

References: two archived screenshot digitizations in reference/enayet from the
previous ENAYET_KOMEGA_Y50_RADIAL8 kit; experiment and Fluent 75-degree curves.
Orientation outer to inner, wall endpoints excluded from RMSE. Kinematic
pressure drop compared with prior OpenFOAM 12 value 0.190497813 at rho=1, not an
experimental pressure drop. Ref comparability depends on matching boundary
conditions, domain and modeled pressure definition.
POST_H482 outputs PROFILE75.csv/png, SECONDARY75.png, SECTIONS.csv,
SWIRL_PATH.png, PRESSURE_HISTORY.csv, metrics.json and FLOW_VERTEX.vtu in
run/enayet_post. The exact transverse section trace is Q1 because side-wall
BF2 polynomials vanish at axial cell endpoints. VTU vertex-only representation
omits BF2 within volume cells. The inherited general postprocessor assumes Ub=1;
H482 section diagnostics use actual case Ub. No actual Enayet swirl dataset is
asserted; the calculated curve is provided for future secondary-flow studies.

Verification evidence/H481: new host driver and wall/aux libraries compiled;
full 36960 mesh native geometry audit; two-update coupled tests on 320-cell
rotated uniform case, 704-cell planar bend, perturbed 704-cell genuinely warped
bend (4 warped faces), 704-cell omega bend with device fields enabled. All 8
monolithic solves met tolerance, maximum assembly discrepancy <1e-15. As
expected, internal two-update cases exited NOT_CONVERGED. The small bend cases
triggered existing H479 matrix_cast FP32 fallback and continued in FP64. Exact
cause not isolated. Fallback is not a physical divergence. No full-sized
nonlinear convergence or CUDA compilation tested. The postprocessor was run on
the small bend and generated plots; those are not benchmark predictions.
