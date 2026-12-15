# Generalized single-region SST — first integration milestone (2026-12-15)

Base: experimental/nodals-lite-thermal-gpu, commit 900d4f2e98ee55ed97736e9937121616af86dc95. The validated branches are unchanged. This is a development branch, not a general-purpose production release.

## Implemented

- Opt-in named exterior patches, complete disjoint face partition, distinct velocity/k/omega values per inlet; reciprocal tau derived for k-tau.
- Multiple outlet patches with the existing common zero natural traction. Nonzero outlet pressures are rejected, not approximated or ignored. Backflow is diagnosed but no new stabilization/backflow turbulence policy is implemented.
- Named physical/slip walls, with mesh traction and turbulence masks checked against case definitions.
- Generic wall force recovery: BF3 normal reaction, direct normal stress, applied wall-state shear, stabilization, leakage and centroid y+. Newtons and Pa use the specified density. Pressure reference is inherited from the flow problem.
- Named patch forces default on, every 20 outer cycles (editable); port pressures and signed flux at report intervals. Existing global pressure drop is area-weighted inlet minus outlet in kinematic units. Named port pressure is in Pa.
- New named cases default to adaptive 30–300, tau target 300, geometry refresh 100 outer cycles. Actual wall state evaluated each cycle. Centroid guard is checked against the cached physical target distance and the normal distance of the owner tetra centroid; mode 4 identifies centroid fallback after a below-centroid candidate was rejected. Partial overlap retains the original integration interval. Momentum and turbulence guards can be disabled independently. Legacy case defaults are retained; explicit guard switches also work with legacy cases.
- Existing monitor expands to 12 plots for named cases (all original general diagnostics plus patch forces, shear, port pressures, port flows). Ahmed-specific legacy plots remain in the legacy 10-plot layout.
- Tagged linear Gmsh tetrahedral mesh to NPZ adapter with explicit length scaling. CAD selection, mesh generation, geometry-aware potential initialization and connected-component validation remain separate work.

## Example case fragment

Merge the following keys into an existing integrated wall-SST case (remove global inlet_speed if present). Inlet k and omega are physical SI values; velocity is a Cartesian vector in m/s. The case writer must provide all physical surface names, including walls. Omitted global inlet_k/inlet_omega/inlet_tau are initialized from the first inlet; global values are initialization values only for the named case.

```json
{
  "turbulence_model": "ktau_sst",
  "backend": "gpu",
  "wall_sampling": "adaptive",
  "adaptive_spalding_min_yplus": 30,
  "adaptive_spalding_max_yplus": 300,
  "adaptive_tau_yplus": 300,
  "adaptive_geometry_refresh": 100,
  "adaptive_centroid_guard": true,
  "adaptive_tau_centroid_guard": true,
  "force_every": 20,
  "report_every": 10,
  "fixed_run_outputs": true,
  "boundaries": {
    "in_a": {"type": "velocity_inlet", "velocity": [2,0,0], "k": 0.1, "omega": 10},
    "in_b": {"type": "velocity_inlet", "velocity": [0,3,0], "k": 0.2, "omega": 20},
    "out_a": {"type": "pressure_outlet", "pressure_Pa": 0},
    "out_b": {"type": "pressure_outlet", "pressure_Pa": 0},
    "body": {"type": "wall_function", "monitor_traction": true},
    "outer_wall": {"type": "wall_function", "monitor_traction": true}
  }
}
```

Input mesh NPZ needs X, E, wall_faces, inlet_faces, outlet_faces, inlet_velocity, initial_velocity, named inlet_patch_NAME/outlet_patch_NAME/patch_NAME triangle arrays. For slip walls supply traction_faces and turbulence_wall_faces excluding slip faces. The adapter constructs these arrays. The same nodal inlet DOF cannot carry contradictory data; conflicting values are rejected. Initial flow is zero away from inlet nodes in the adapter; this is not a robust initialization claim for arbitrary geometry.

From turbulence/nodals_lite, for an existing named Gmsh mesh (meshio required):
```sh
python wall_sst/named_mesh.py geometry.msh model.case meshes/model.npz --scale 0.001
```
Use scale 1 for metres; 0.001 only for millimetres. Set mesh and output paths in the editable case, then run the existing wall-SST entry point:
```sh
python wall_sst/run_wall_sst.py model.case
```

## CPU checks actually performed in development environment

- test_generalized.py: partition, inlet scalar conversion, conflicting nodes, unsupported nonzero pressure, outward normal flux, backflow and pressure units: PASS.
- test_named_mesh.py: 384-tet connected cube, 2 independent inlets, 2 outlets, 2 wall patches, slip mask and scale: PASS.
- test_patch_forces.py: tetrahedron pressure force with density 2, closed surface sum zero, tangential shear addition, selected-patch filtering: PASS using the existing reaction routine reconstructed locally from the published source.
- test_guard.cpp: centroid distance comparison incl. equality and disabled guard: PASS.
- test_a7_guard.py: actual modified a7_adaptive_sampler.cpp compiled with g++ and OpenMP, disabled guarded ABI vs legacy entry point exact parity, interval below centroid, partial overlap, rejected shorter fallback and separate guard switches: PASS. The locally compiled source blob hash was 3e9e255bc98aa5a2089d8b2cff0e62119ebbb8b9.
- No full repository clone in development environment (network/DNS blocked). Python driver and monitor integration were edited via GitHub connector; whole nonlinear CPU/GPU solve, full benchmark parity, CAD/Gmsh file import and Windows builds are NOT verified here. The integrated adaptive runner remains GPU-only, and the CPU-OMP branch has not been merged.

Reproduce CPU component checks (no CUDA):
```sh
cd turbulence/nodals_lite/wall_sst
python test_generalized.py
python test_named_mesh.py
python test_patch_forces.py
g++ -std=c++17 -O2 test_guard.cpp -o /tmp/nodals_guard && /tmp/nodals_guard
g++ -std=c++17 -O2 -fopenmp -shared -fPIC a7_adaptive_sampler.cpp -o /tmp/liba7_general.so
python test_a7_guard.py /tmp/liba7_general.so
```

## Remaining milestones

M1/M2: full pipe/Ahmed parity and multiport flow splitting; independent nonzero pressure outlets require assembly and Schur/BC verification; robust backflow treatment. M3/M4/M5: integrated flow regression, realistic coarse-wall fallback, force and monitor performance and accuracy. M6: remove circular-pipe assumptions from the strong-no-slip laminar SIMPLE runner and validate branching flow. M7: LiteSolve CAD patch mapping and async QProcess integration. M8: integrate M5 OpenMP with current invariant SST variants, including adaptive wall state upload, verify CPU/GPU parity. M9: CMake, DLL exports and cross-platform loading/packaging, Windows/Linux numerical verification.
