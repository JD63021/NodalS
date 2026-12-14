# Spherex T10-A: conforming mesh and two fluid flow calculations

Requires the existing T9 kit **with the live monitor patch**, the existing SST libraries/source, Python NumPy/SciPy, and Gmsh Python bindings (`python -m pip install gmsh` if needed). The three original STEP files remain in Downloads. Run from turbulence/nodals_lite.

- Mesh and both flows: `bash RUN_SPHEREX.sh cases/spherex_T10A.case`
- Mesh only (recommended for first geometry inspection): `bash RUN_SPHEREX.sh cases/spherex_T10A.case --mesh-only`
- Reuse latest successful mesh: `bash RUN_SPHEREX.sh cases/spherex_T10A.case --reuse-mesh`
- Post: `python POST_SPHEREX.py cases/spherex_T10A.case`
- Reopen monitor: `python MONITOR_SPHEREX.py cases/spherex_T10A.case`

Gmsh OCC fragment provenance retains material identity. Both fluid-solid interfaces must consist of identical global node tags and triangles; the complete exterior triangle partitions are checked. The .msh geometry is in mm; NPZ and VTU are in metres. Fluid1 (blue) is named hot; fluid2 (red) is named cold. Default inlet is the side port and the other port is outlet. Set inlet_port to axial to reverse a region. Re based on the equivalent inlet diameter, not the unknown local hydraulic diameters of the narrow passages. Potential flow initialization is a Neumann Laplace solve with mass-lumped gradient projection; inlet is then enforced exactly. Both solvers use centroid k-tau SST, all inner tolerances 0.1, and original T9 live logging. Flow result acceptance is not a physical benchmark.

This package does not yet solve temperature. T9's pipe-axis assumptions must be replaced by outward normals for all outlet integrations, and inlet/outlet flux diagnostics must be generalized before doing CHT. Preserve region NPZ and exact interface maps. The solid exterior is reserved for future insulated thermal boundary conditions. VTU contains velocity, pressure, nut, and material ID (0 hot, 1 cold, 2 solid); steel velocity is zero and its pressure/nut entries are placeholders. It exports P1 nodal velocity without BF3 enrichment.

CAD inspection: all three valid single solids; two fluid-solid face correspondences by area and centroid: 164 and 148; fluid-fluid minimum CAD distance 0.466688 mm. CAD face sizes and narrow gaps may require more refinement. Initial size settings are exploratory, not a resolution guarantee. Native Gmsh meshing and CUDA execution not tested in preparation environment; Python syntax and potential initialization on a six-tet cube tested. No changes to existing solvers.
