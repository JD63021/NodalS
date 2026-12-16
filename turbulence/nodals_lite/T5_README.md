# T5 — dimensional solid conduction

Additive, standalone NumPy/SciPy CPU suite. No changes to existing flow or temperature code, no CUDA compilation. The reusable `assemble_conduction` accepts conforming P1 tetrahedra, per-element material IDs, thermal conductivity (W/m/K) and volumetric source (W/m^3). It returns the global stiffness (W/K), load (W), and element data for flux recovery. Temperature is solved relative to a reference to avoid unnecessary cancellation. Density and heat capacity are nominal metadata, unused in steady conduction.

Run from the nodals_lite root:

```
xdg-open cases/thermal_T5_solid.case
bash RUN_SOLID_T5.sh cases/thermal_T5_solid.case
python POST_SOLID_T5.py cases/thermal_T5_solid.case
python POST_SOLID_T5.py cases/thermal_T5_solid.case --plot
```

Four 3D tests, two resolutions by default; all unprescribed faces have natural zero heat flux. The slab is subdivided into conforming tetrahedra and the cylinders are polygonal concentric-ring prism subdivisions (not Delaunay). The composite mesh shares interface nodes exactly; its conductivity jumps cellwise. The interface reaction is recovered separately on each material from its own element residuals. Positive reaction heat means outward from that region. The direct Fourier heat flux uses raw element gradients and is diagnostic, not the acceptance criterion. Energy compares with actual discrete volume, whereas analytical circular heat uses the ideal radius. L2 RMS is evaluated using four-point volume quadrature against the analytical solution, divided by the analytical temperature span for the percent column; it is a quadrature estimate. The linear slab is an exact P1 patch test so the convergence order is not meaningful. Default PASS checks: relative linear residual <1e-9, reaction energy and interface balance <1e-7 percent, Dirichlet error <1e-10 K, matrix symmetry <1e-12 relative, temperature RMS <2% of exact span. Direct flux is not forced to balance. The suite writes fine-level checkpoint NPZ and VTU by default; set save_vtu=false to omit fields, levels=[1] for coarse only. Optional plotting requires Matplotlib. All material values are nominal benchmarks, not certified grades. Only constant isotropic conductivity, steady conduction and conforming interfaces are covered; no fluid coupling yet.
