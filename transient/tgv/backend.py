#!/usr/bin/env python3
"""Mixed-precision BDF1/BDF2 Taylor-Green solver."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import itertools
import hierarchy

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
I, F, P = ct.c_int, ct.c_float, ct.c_void_p


class Mesh(ct.Structure):
    _fields_ = [(k, I) for k in "n ne nc".split()] + [
        (k, P)
        for k in "xyz load tet row col diag trans mask off ids sr sc sd er cs slot dof initial".split()
    ]


class Options(ct.Structure):
    _fields_ = [
        (k, I)
        for k in "steps picard restart cap sweeps pcg pmis verbose graph periodic mode pre post refresh audit order".split()
    ] + [
        (k, F)
        for k in "dt nu supg pspg graddiv damping linear_tol picard_rtol steady_tol omega patch_omega".split()
    ]


Report = ct.CFUNCTYPE(I, I, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double))


def compile_code(cpu, pmis=False):
    compiler = (
        os.environ.get("CXX", "g++")
        if cpu
        else os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    )
    if not shutil.which(compiler):
        raise SystemExit(f"Compiler {compiler} missing. Set NVCC or use --cpu.")
    cmd = [compiler, "-O3", "-std=c++17", "-shared"]
    if cpu:
        cmd += ["-fPIC"]
    else:
        arch = os.getenv("CUDA_ARCH", "sm_86")
        cmd += ["-x", "cu", "-arch=" + arch, "--default-stream", "per-thread", "-Xcompiler=-fPIC"]
        if pmis:
            cmd += ["-DSMP_PMIS"]
    cmd += ["src/tgv.cpp"]
    stamp = hashlib.sha256(repr(cmd).encode())
    for directory in ["src", "vendor"]:
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file():
                stamp.update(path.read_bytes())
    folder = ROOT / "build"
    folder.mkdir(exist_ok=True)
    out = folder / ("tgv_" + stamp.hexdigest()[:16] + ".so")
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}.tmp.so")
        print("Building", " ".join(cmd), flush=True)
        subprocess.run(cmd + ["-o", str(tmp)], cwd=ROOT, check=True)
        tmp.replace(out)
    return out


def positions(A, i, j):
    r = np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr))
    keys = r * A.shape[1] + A.indices
    del r
    idx = np.empty(i.size, dtype=np.int32)
    # Bound temporary storage for the 201 million element-to-block lookups.
    for start in range(0, i.size, 2**22):
        part = slice(start, start + 2**22)
        seek = i[part].astype(np.int64) * A.shape[1] + j[part]
        found = np.searchsorted(keys, seek)
        if not np.all(keys[found] == seek):
            raise ValueError("graph lookup failed")
        idx[part] = found
    return idx


def cube(c):
    """Mirror a six-simplex cube on each axis. Use physical vertices for
    geometry, and independent periodic nodes for every algebraic operation."""
    N = c["N"]
    if N not in (16, 32, 64, 128):
        raise ValueError("The registered meshes are 16^3, 32^3, 64^3 and 128^3")
    stride = N + 1
    ijk = np.indices((stride,) * 3).reshape(3, -1).T.copy()
    dof = (ijk % N) @ np.array([N * N, N, 1])
    xyz = (ijk - N // 2) * (2 * np.pi / N)
    base = np.indices((N,) * 3).reshape(3, -1).T
    offsets = []
    for perm in itertools.permutations(range(3)):
        offsets.append(
            np.vstack((np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(perm)], axis=0)))
        )
    # Copy only the reflection pattern from the next cube along x.
    # This preserves all nodes, periodic faces and the analytic nodal fields.
    parity = base % 2
    if c.get("split", "mirror") == "shift_x":
        parity[:, 0] ^= 1
    ijkt = base[:, None, None, :] + (
        np.array(offsets)[None, :, :, :] ^ parity[:, None, None, :]
    )
    tet = (ijkt @ np.array([stride**2, stride, 1])).reshape(-1, 4)
    del ijkt
    tet = tet.astype(np.int32)
    det = np.linalg.det(xyz[tet[:, 1:]] - xyz[tet[:, :1]])
    neg = det < 0
    tet[neg, 1:3] = tet[neg, 1:3][:, ::-1]
    if not np.allclose(np.abs(det), (2 * np.pi / N) ** 3):
        raise ValueError("bad tetrahedra")
    n = N**3
    x, y, z = ((base - N // 2) * (2 * np.pi / N)).T
    # Unit velocity and length scales. The only pressure constraint is p[0]=0.
    pressure = (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2) / 16
    initial = np.stack(
        [
            np.sin(x) * np.cos(y) * np.cos(z),
            -np.cos(x) * np.sin(y) * np.cos(z),
            np.zeros(n),
            pressure - pressure[0],
        ]
    )
    mask = np.full(n, 7)
    load = np.zeros((4, n))
    dof = dof.astype(np.int32)
    conn = dof[tet]
    rows = np.repeat(conn, 4, axis=1).ravel()
    cols = np.tile(conn, (1, 4)).ravel()
    g = sparse.csr_matrix((np.ones(rows.size, dtype=bool), (rows, cols)), shape=(n, n))
    g.sort_indices()
    s = g @ g if c["solver"] == "simple" else g
    s.sort_indices()
    nodes = np.arange(n)
    r = np.repeat(nodes, np.diff(g.indptr))
    sr = r if s is g else np.repeat(nodes, np.diff(s.indptr))
    colors = np.full(n, -1)
    for i in range(n):
        used = set(colors[g.indices[g.indptr[i] : g.indptr[i + 1]]])
        t = 0
        while t in used:
            t += 1
        colors[i] = t
    assert np.all((r == g.indices) | (colors[r] != colors[g.indices]))
    offsets = np.r_[0, np.bincount(colors).cumsum()]
    if max(16 * g.nnz, s.nnz, 4 * n * (1 + c["restart"])) >= 2**31:
        raise ValueError("M4 graph exceeds 32-bit indices")
    data = [
        xyz,
        load,
        tet,
        g.indptr,
        g.indices,
        positions(g, nodes, nodes),
        positions(g, g.indices, r),
        mask,
        offsets,
        colors.argsort(),
        s.indptr,
        s.indices,
        positions(s, nodes, nodes),
        sr,
        positions(s, r, g.indices),
        positions(g, rows, cols),
    ]
    arrays = [
        np.ascontiguousarray(x, dtype=np.float32 if i < 2 else np.int32) for i, x in enumerate(data)
    ]
    arrays.extend(
        [np.ascontiguousarray(dof, dtype=np.int32), np.ascontiguousarray(initial, dtype=np.float64)]
    )
    m = Mesh(n, len(tet), len(offsets) - 1, *[x.ctypes.data for x in arrays])
    return m, arrays


MODES = ("simple", "point", "block", "asm")
D = ct.c_double
Trace = ct.CFUNCTYPE(I, I, I, D, D, D, I, D)


def integrate(c, cpu, m, arrays, lib, accepted, iteration):
    plan, keep = hierarchy.build(m, arrays, dict(c, periodic=True))
    params = dict(
        c, mode=MODES.index(c["solver"]), nu=1 / c["Re"], steady_tol=0, pmis=False, periodic=True
    )
    if c["solver"] == "point":
        params["omega"] = c["point_omega"]
    if cpu:
        params["graph"] = False
    opt = Options(**{k: params[k] for k, _ in Options._fields_})
    solver = ct.CDLL(str(lib)).tgv_run
    solver.argtypes = [Mesh, Options, I, ct.POINTER(hierarchy.Plan), Report, Trace, P, I]
    solver.restype = I
    failure = []

    @Trace
    def trace(*args):
        try:
            iteration(*args)
            return 0
        except BaseException as e:
            failure.append(e)
            return 1

    @Report
    def report(step, ptr, stats):
        try:
            state = np.ctypeslib.as_array(ptr, shape=(4, m.n))
            row = dict(step=step, time=step * c["dt"], order=c["order"] if step > 1 else 1)
            for i, key in enumerate(
                "picard fgmres worst_linear mom cont change seconds buffer_MiB coarse_builds mg_setups step_r0 step_r step_rel".split()
            ):
                row[key] = int(stats[i]) if i in (0, 1, 8, 9) else stats[i]
            if not np.isfinite(list(row.values())).all() or not np.isfinite(state).all():
                raise ValueError("nonfinite solution or residual")
            accepted(row, state)
            return 0
        except BaseException as e:
            failure.append(e)
            return 1

    err = ct.create_string_buffer(1024)
    if solver(m, opt, len(keep), plan, report, trace, err, len(err)):
        if failure:
            raise failure[0]
        raise RuntimeError(err.value.decode())
