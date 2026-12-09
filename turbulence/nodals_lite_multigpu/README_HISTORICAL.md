# NodalS M6 rotated/general tagged tetrahedral RANS + fixed-cycle profiling

Based on M5, preserving coupled and segregated GS, single-cycle and nested SIMPLE, reciprocal SST k-tau, centroid Spalding traction and dependent BF3. No GitHub changes. CPU tested; CUDA changes must be compiled and tested on workstation. M5 CUDA namespace error corrected (`::ck`).

## Build and run
```
bash BUILD.sh gpu
bash RUN.sh cases/straight_coupled_nested_block.case
bash RUN.sh cases/rotated_coupled_nested_block.case
bash RUN.sh cases/rotated_segregated_nested_block.case
python POST.py
```
Cases are JSON editable. `simple_maxiter=1` selects single-cycle; nested cases use 300. `schur_approximation=diagonal_A` preserves M5; `block_A` uses inverse symmetric 3x3 nodal A blocks in both Schur and velocity correction. Rotation changes componentwise GS ordering, so only coupled block-Schur runs are expected to have roundoff-equivalent intermediate iterates. Existing diagonal mode failed on the rotated nested CPU test (nonpositive PCG rho); block mode fixed it. No change to underlying A/B/D/G/C equations. Both rotated nested CPU cases satisfied field-change stopping criterion only, not all local frozen residual tolerances. Single-cycle options are not claimed converged. The generalized straight CPU result differs slightly from M5 because the wall distance is now to the faceted geometry, not the analytic cylinder.

## General mesh interface
NPZ: X(n,3), E(ne,4) zero-based linear tetrahedra, wall_faces/inlet_faces/outlet_faces (triangular vertex IDs covering the exterior once), inlet_velocity(n,3), initial_velocity(n,3). All wall/inlet/outlet detection from tags; no global axis, cylindrical radius, Re or pipe length used in assembly. Molecular viscosity and inlet turbulence values come from case. No support yet for arbitrary multiple BC types, pressure BCs other than natural traction-free outlet, moving walls or arbitrary inlet k/tau profiles. Optional section_nodes, section_tri, section_area, section_s, axis, diameter are pipe diagnostic metadata only. Wall distance is exact nearest triangle for each 27-point Duffy quadrature location, CPU BVH. It currently consumes 216 bytes/cell and is uploaded on each scalar assembly; optimization deferred. No persistent GPU sessions yet.

`python IMPORT_GMSH.py geometry.msh meshes/general.npz --velocity 0 0 1` imports Gmsh ASCII v2.2 first-order tetrahedra with named physical surfaces wall/inlet/outlet. It specifies uniform inlet and initial velocity vectors; edit the NPZ arrays for custom profiles. Copy a case and change mesh, nu, inlet_k, inlet_tau, output. The provided pipe regression is made of subdivided extruded 2-D Delaunay triangles, not a true 3-D Delaunay mesh. Mesh importer allows independently generated pure 3-D Delaunay meshes; no Gmsh runtime in this environment.

## Serial scaling
```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python SCALE.py --backend gpu --mode both --rings 2 4 8 16 --cycles 10
python POST_SCALE.py
```
960, 7680, 61440, 491520 nominal tetrahedra; actual counts printed. Each process completes before the next starts, exactly 10 nonlinear updates with one SIMPLE correction each. No early stopping; not a physical convergence test. AMG-PCG iterations can vary; report PCG work and misses. `--meshes mesh1.npz mesh2.npz ...` uses external tagged tetra meshes. Setup includes host BC/Schur, AMG setup/update, packing and native allocation/upload; SIMPLE timer starts after native allocation and synchronization, ends after iteration synchronization. Flow assembly, scalar solves, projection, diagnostic reassembly and initial geometry preparation measured separately. Timers include relevant host/device transfers. `peak_native_buffer_bytes` tracks simultaneous native Buf allocations, CPU allocations in CPU mode or device allocations in CUDA mode, not total process VRAM including context/driver. Host peak RSS separately recorded. No strict linear scaling guarantee (variable PCG work, BVH/sorting, sparse products, bandwidth and launch costs). The included CPU scale pilot has three completed runs; fourth was interrupted. It is not a GPU benchmark.
