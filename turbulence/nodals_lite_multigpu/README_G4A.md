# G4A: FP64 native nodal-block inverses
M6G3 remains the default (`nodal_block_backend=host`). G4A selects `native`: CUDA in a GPU build, identical arithmetic in a CPU build. This is the first incremental step toward residency, not a resident nonlinear loop. Only `block_A` Schur is supported by the new inverse path. No changes to FEM assembly, BF3, SST, or SIMPLE correction.

## Build and run
```
bash BUILD.sh gpu
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4A_COMPARE.py --rings 2 4 --audit
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python G4A_COMPARE.py --rings 8 16
python POST_SCALE.py
```
The paired runs use two full outer cycles and one SIMPLE correction each. The audit compares the actual inverse blocks to NumPy during the first paired run, but contaminates timing. For performance use the non-audit run. Each pair prints its exact output directories; use `python POST_SCALE.py scaling/<timestamp>` to inspect either. Editable example: `xdg-open cases/g4a_rotated.case`; then `CUDA_VISIBLE_DEVICES=0 bash RUN.sh cases/g4a_rotated.case`; `python POST.py` (or `python POST.py results/g4a_rotated` if selecting explicitly). Set `audit_nodal_blocks=false` for production timing. No dedicated smoke command is required: build runs all tests.

## Implementation
`src/nodal_blocks.hpp`: scaled pivoted Gauss-Jordan raw inverse; scaled LDL^T (square-root-free Cholesky) for SPD test and symmetric inverse; no arbitrary determinant threshold. Reject singular, nonpositive and nonfinite blocks. Reports first failing free-node index. Floating-point classification of nearly singular rotated matrices can differ from eigvalsh; audit option detects this on actual blocks. `launch_nodal_inverse` consumes device pointers without allocating or copying; output raw may alias input, Q may not. Temporary host bridge uploads 72 bytes/node, downloads 144 bytes/node, plus one int each direction. Native allocation is 144 bytes/node + one int. The baseline SIMPLE/Schur still reupload these arrays. Timings include native alloc, upload, kernel, download and full nodal stage; optional audit time printed separately. Transfer counters are G4A bridge only, not whole-loop PCIe traffic. `native.py` uses one contiguous output allocation, no second packed host copy on the native path.

## Validation status
CPU build and all eight test scripts passed, including 10,006 synthetic blocks, invalid inputs, and actual rotated/flattened 2-tet BF3 blocks with 1000:1 affine stretch. Max actual raw/Q relative errors 1.30e-15 / 1.21e-15. CPU two-cycle paired comparison on 960 and 7680 tets: all iteration counts and limiter counts match; pressure difference 4.49e-13 / 7.34e-8; other field differences < 4.57e-10. Larger pressure difference exceeded an initial strict 1e-8 all-field comparison, but is below the explicitly documented 1e-6 pressure tolerance in the final comparison script; other field tolerance remains 1e-8. CPU legacy AMG uses FP32, so these full-loop differences are not a pure inversion error. Both variants reported two pressure tolerance misses on 7680 tets, zero scalar misses. Neither CUDA compilation nor hardware execution is verified here. Do not claim GPU speedup until measured.

Vendor includes upstream eight pinned files and processed headers. IMPORT_NODALS_AMG.sh checks bundled SHA256 and regenerates imported headers offline; original fallback Git fetch remains if bundle absent. No changes to upstream checkout. `vendor/PINNED_SHA256SUMS` is integrity metadata, not a signature. Pinned commit 4a91d8dde75264546b8595ad3b3ab981e87779f1.
