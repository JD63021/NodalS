# L0: NodalS-lite laminar pipe verification (experimental)

Base: JD63021/NodalS `NodalS-lite` (integrated wall-SST branch, 2026-12-14). Install into a separate worktree, not the validated SST checkout. `INSTALL_LAMINAR.py` adds only an opt-in dispatch to `run_general.py`. The original SST runner and native kernels are untouched.

## Physics

P1/P1 velocity-pressure, invariant Bazilevs SUPG/PSPG/grad-div, existing native SIMPLE and cached pressure AMG. Laminar flow uses zero turbulent viscosity, zero turbulence kinetic energy supplied to the momentum assembler, no turbulence transport, no wall-distance evaluation, no BF3, and a zero wall-model mask. Velocity is strongly zero on wall nodes, including the inlet/outlet rims. The outlet is the existing natural total-traction boundary; do not additionally pin pressure. End effects can therefore affect the total pressure drop. Compare the developed-region pressure slope (40–80% of L) independently. The pressure unknown is kinematic (m²/s²); multiply by density to obtain Pa. No temperature equation, gravity, or thermal property variation yet.

## Run

From `turbulence/nodals_lite`:

```
python INSTALL_LAMINAR.py
python laminar_mesh.py meshes/laminar_pipe50_sym_69k.npz
xdg-open cases/laminar_pipe50.case
CUDA_VISIBLE_DEVICES=0 bash RUN_LAMINAR.sh cases/laminar_pipe50.case
# Separate terminals, same directory:
python MONITOR_LAMINAR.py cases/laminar_pipe50.case
python POST_LAMINAR.py cases/laminar_pipe50.case
```

Use the same existing globally symmetric pipe NPZ instead by setting `mesh` to its absolute path in the editable case. Required NPZ keys: X, E, wall_faces, inlet_faces, outlet_faces. Existing extruded section metadata is optional and enables extra section diagnostics. If a Gmsh `.msh` is available instead, the optional `IMPORT_LAMINAR_MSH.py` reads linear tetrahedra with meshio and identifies inlet/outlet by planar coordinates; use `--axis` to choose the flow direction. It does not regenerate or reorient the mesh geometry. The supplied fallback mesh generator enforces reflection symmetry across the x=0 and y=0 planes, not necessarily arbitrary rotations or z reflection. `nr=6,nz=80` gives 69120 tets and 13689 nodes. For refinement, choose another filename and use `--nr 10 --nz 100`. The user-selected mesh is never silently replaced.

`Re` fixes the mean inlet speed through `U=Re*nu/D`, using the mesh diameter unless `diameter` is specified. `parabolic`, `plug`, `mesh_p1` are available; the last reads `inlet_velocity` from the NPZ. Every profile is flux-normalized on the actual triangulated inlet after enforcing wall no-slip. `initialization` may be `parabolic` or `zero`; initial pressure is zero in either case. For a CPU run choose `backend=cpu`, `amg_backend=legacy`, and suitable `host_threads`. For GPU, the default PMIS path builds or reuses published-ABI libraries in `build/`; never copy the incompatible integrated `wall_sst/build` binaries. If old libraries were built for a different ABI/backend, remove the relevant generated libraries and rerun. CUDA_ARCH, NVCC, CXX remain configurable.

`RUN_LAMINAR.sh` launches the nonlinear solve directly and includes initial native assembly checks. Cases are not rewritten or locked. Each run uses a timestamped output directory with case.json, history.json, checkpoint.npz, result.json and VTU output. A non-converged run returns 3 after saving results. Monitor and postprocessing can be reopened independently. No generated files should be committed.

## Reference values

D=0.0889 m, L=50D, nu=1.460735e-5 m²/s, rho=1 kg/m³, Re=200: Ub=0.0328624296963 m/s, delta p=0.00863951428435 Pa, f_D=0.32. The geometric area is the polygonal inlet area, not pi R²; diagnostic reference Re uses integrated inlet flux and nominal D. Profile error is integrated over interior tetrahedra (40–80% L) using a degree-five symmetric positive rule. Direct wall shear uses the P1 element gradient and can converge more slowly than the pressure slope. No forced-convection model has been added yet.

## Test status

Python syntax and shell syntax checked. Fallback mesh generation, complete exterior tagging, x/y reflection connectivity, and the three flux-normalized inlet options tested. Synthetic analytic pressure and P1-interpolated parabolic velocity on fallback mesh reproduce pressure-drop/slope and flux diagnostics to roundoff, with 0.7174% interpolated velocity L2 error and -6.569% direct shear error. This is a diagnostic/interpolation audit, **not a computed Navier–Stokes solution**. VTU output checked for generation. The optional Gmsh importer was syntax-checked but has not been run against the user's actual mesh. The native GPU/CPU integration has been inspected against the repository source but has not been built or executed here. The first local full run is the production verification; compare convergence, pressure-drop, slope, velocity profile, and mass conservation before committing.
