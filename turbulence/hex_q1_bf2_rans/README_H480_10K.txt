H480 mesh scaling experiment; uses validated H479 binaries unchanged.
Mesh created using the existing MAKE_RE5M.py generator:
python3 MAKE_RE5M.py --core 8 --rings 6 --axial 39 --length 50 --re 1000000 --yplus 150 --out meshes/h447_50D_RE1M_Y150_H480_10K.msh
9984 hexes, 10920 nodes, 32 circumferential segments, 6 graded radial rings, 39 axial layers.
Native hex_mesh.hpp reader and topology check passed; geometry Jacobians positive at all 27 quadrature points per cell and generator additionally checks corners. No full flow simulation performed here.
Same settings as successful H479 Re1M, except mesh/output and pressure geometry cache cap 96 MiB (rather than 32) to retain the same enabled cache path on the larger mesh. Volume geometry cache remains disabled. Uniform 27-point quadrature. No checkpoint restart.
Run: python3 RUN_H479.py cases/H479_H480_RE1M_10K_B_TIMED.case
Post: python3 POST_H479.py (selects latest H479_* run, or pass exact run directory).
