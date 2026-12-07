H473C: fixed mapped geometry reuse in momentum and pressure auxiliary kernels.
Requires installed, successfully built H473 (including generated build_h473/source,
pcd_export_h473, RUN_50D_H473.py and existing wall/scalar/PCD libraries).
Build two replacement shared libraries: CUDA_ARCH=sm_86 bash BUILD_H473C.sh cuda.
RUN_H473C.py uses the original executable and driver, pointing to the new libraries.
Both full-run editable cases retain all H473 physics, including SUPG.
Geometry is computed on the host once and uploaded as packed quadrature records;
BF2 jets stored per wall face and quadrature point, not per velocity basis pair.
Pressure records store only N, grad and weighted Jacobian. Momentum records also
store mapped Hessians and metric. Geometry caps are separate, in MiB. Zero or
required memory exceeding cap uses the original recompute path for that backend.
Caps apply to geometry buffers only, not overall memory. They are not a guarantee
of free device memory. Set caps lower if needed. Fixed mesh/order within process.
All nonlinear coefficients, wall/SST, scalar, residual and preconditioner operations
unchanged. Dense pairwise contractions and CSR scatter maps not cached in this
patch; no full-device residency claim. First-call timings include setup, so do
not add inclusive timing rows; compare median dynamic calls separately.
Host build and internal two-update tests verified; no NVCC or GPU available here.
Evidence directory retains selected diagnostic lines; cap exhaustion uses same
fallback branch as cap=0 (tested curved case). Uniform quadrature audited against
CPU; mixed runs use existing H473 audit policy. Full GPU runs remain unverified.
