"""Short independent checks only. Does not run the full benchmark."""

import argparse
import json
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import backend
import run
from fields import Diagnostics


def direct_residual(c, mesh, data, state, previous, older=None):
    # Reevaluate the nonlinear equations as field values at quadrature
    # points. No native operator, no assembled blocks and no moment formulas.
    xyz, load, tet = data[:3]
    n = mesh.n
    nodes = data[16][tet]
    xx = xyz[tet].astype(float)
    array = np.ones((len(tet), 4, 4))
    array[:, :, 1:] = xx
    volume = np.linalg.det(array) / 6
    grads = np.linalg.inv(array)[:, 1:, :].transpose(0, 2, 1)
    u = state[:3].T[nodes]
    last = previous[:3].T[nodes]
    p = state[3, nodes]
    grad_u = u.transpose(0, 2, 1) @ grads
    grad_p = np.einsum("ei,eia->ea", p, grads)
    div = np.trace(grad_u, axis1=1, axis2=2)
    stress = (grad_u + grad_u.transpose(0, 2, 1) - (2 / 3) * div[:, None, None] * np.eye(3)) / c[
        "Re"
    ]
    metric = grads[:, 1:].transpose(0, 2, 1) @ grads[:, 1:]
    visc = 36 * np.sum(metric**2, axis=(1, 2)) / c["Re"] ** 2
    defect = np.zeros((n, 4))
    # Compute the BDF history directly with all three mass contributions.
    derivative = (
        (u - last) / c["dt"]
        if older is None
        else (3 * u - 4 * last + older[:3].T[nodes]) / (2 * c["dt"])
    )
    qpts = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4
    for N in qpts:
        wind = N @ u
        conv = np.einsum("eab,eb->ea", grad_u, wind)
        material = N @ derivative + conv
        strong = material + grad_p
        tau = (visc + 4 / c["dt"] ** 2 + np.einsum("ea,eab,eb->e", wind, metric, wind)) ** (-0.5)
        tc = 1 / (tau * np.sum(grads[:, 0] ** 2, axis=1))
        for i in range(4):
            grad = grads[:, i]
            test_adv = (wind * grad).sum(axis=1)
            mom = N[i] * material + np.einsum("eab,eb->ea", stress, grad)
            mom += grad * (c["graddiv"] * tc * div - p @ N)[:, None]
            mom += c["supg"] * (tau * test_adv)[:, None] * strong
            cont = -N[i] * div - c["pspg"] * tau * (strong * grad).sum(axis=1)
            np.add.at(defect, nodes[:, i], (volume / 4)[:, None] * np.column_stack([mom, cont]))
    defect[0, 3] = 0.0
    return np.linalg.norm(defect)


def mesh_checks(c, m, a):
    xyz, load, tet = a[:3]
    dof, initial = a[16:]
    n = c["N"]
    assert m.n == n**3 and m.ne == 6 * n**3 and xyz.shape == ((n + 1) ** 3, 3)
    assert not load.any() and np.all(a[7] == 7)
    assert initial[3, 0] == 0 and np.max(abs(initial[2])) == 0
    assert np.isclose(0.5 * np.mean((initial[:3] ** 2).sum(axis=0)), 0.125)
    for d in range(3):
        ids = dof.reshape((n + 1,) * 3)
        assert np.array_equal(ids.take(0, axis=d), ids.take(n, axis=d))
    # Every periodic triangular face has exactly two owners.
    nodes = dof[tet]
    triangles = np.vstack([np.delete(nodes, j, axis=1) for j in range(4)])
    face = np.sort(triangles.astype(np.int64), axis=1) @ np.array([m.n**2, m.n, 1])
    assert np.all(np.unique(face, return_counts=True)[1] == 2)
    dx = np.linalg.det((xyz[tet[:, 1:]] - xyz[tet[:, :1]]).astype(float)) / 6
    assert np.all(dx > 0) and np.isclose(dx.sum(), (2 * np.pi) ** 3)
    diag = Diagnostics(a, 1 / c["Re"])
    stats, fields = diag.evaluate(initial, True)
    for state in (initial, np.random.default_rng(156).standard_normal(initial.shape)):
        compact, _ = diag.evaluate(state, False)
        direct, _ = diag.evaluate(state, True)
        for key in compact:
            assert np.isclose(compact[key], direct[key], rtol=1.0e-10, atol=1.0e-12), key
    u = initial[:3].T[nodes]
    mass = 0.5 * np.sum(dx * ((u**2).sum((1, 2)) + (u.sum(1) ** 2).sum(1))) / 20 / dx.sum()
    assert np.isclose(mass, stats["energy"], rtol=1e-12)
    assert np.isclose(
        stats["viscous"], (2 * stats["enstrophy"] + 4 / 3 * stats["div_rms"] ** 2) / c["Re"]
    )


def series_checks(path, c, steps, vtk):
    n = c["N"]

    def check(pvd, expected):
        records = ET.parse(pvd).findall("./Collection/DataSet")
        assert len(records) == len(expected)
        for rec, k in zip(records, expected):
            assert float(rec.attrib["timestep"]) == k * c["dt"]
            assert (pvd.parent / rec.attrib["file"]).resolve() == (
                path / f"vtu/tgv_{k:07d}.vtu"
            ).resolve()
            assert (pvd.parent / rec.attrib["file"]).is_file()

    check(path / "tgv.pvd", steps)
    snapshots = sorted((path / "pvd").glob("*.pvd"))
    expected = steps[:: c["pvd_every"]]
    if expected[-1] != steps[-1]:
        expected.append(steps[-1])
    assert len(snapshots) == len(expected)
    for file, last in zip(snapshots, expected):
        assert file.stem == f"through_{last:07d}"
        check(file, [s for s in steps if s <= last])
    files = sorted((path / "vtu").glob("*.vtu"))
    assert len(files) == len(steps)
    for file, k in zip(files, steps):
        if not vtk:
            continue
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
        from vtkmodules.util.numpy_support import vtk_to_numpy

        reader = vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(file))
        reader.Update()
        grid = reader.GetOutput()
        assert (
            not reader.GetErrorCode()
            and grid.GetNumberOfPoints() == (n + 1) ** 3
            and grid.GetNumberOfCells() == 6 * n**3
        )
        assert grid.GetFieldData().GetArray("TimeValue").GetValue(0) == k * c["dt"]
        for key in ("U", "p", "speed", "vorticity", "vorticity_mag", "Q"):
            values = vtk_to_numpy(grid.GetPointData().GetArray(key)).reshape(
                n + 1, n + 1, n + 1, -1
            )
            assert np.isfinite(values).all()
            for axis in range(3):
                assert np.array_equal(values.take(0, axis), values.take(n, axis))
        for key in ("div_U", "Q_cell", "vorticity_cell"):
            assert grid.GetCellData().GetArray(key).GetNumberOfTuples() == 6 * n**3


def check_split():
    """Hold periodic nodes and fields fixed, change all body diagonals."""
    c = json.loads((run.ROOT / "tgv32.case").read_text())
    alt = json.loads((run.ROOT / "tgv32_shift.case").read_text())
    for k in c:
        if k not in ("vtu_every", "pvd_every"):
            assert c[k] == alt[k], k
    _, a = backend.cube(c)
    mesh, b = backend.cube(alt)
    for k in (0, 1, 16, 17):
        assert np.array_equal(a[k], b[k])
    # Every group of six simplices shares its first and last vertices.
    ends = lambda x: np.sort(x[2][::6, [0, 3]], axis=1)
    assert np.all(np.any(ends(a) != ends(b), axis=1))
    mesh_checks(alt, mesh, b)
    print("PASS   32³ shifted mesh, paired faces, equal nodes and data, changed diagonals")


def check(gpu=False, vtk=False, n=16):
    cpu = not gpu
    c = json.loads((run.ROOT / f"tgv{n}.case").read_text())
    c.update(steps=5, vtu_every=2, pvd_every=2, monitor=False, solver="point", order=2, refresh=0)
    m, a = backend.cube(c)
    mesh_checks(c, m, a)
    lib = backend.compile_code(cpu)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        states = [a[-1]]
        rows = []

        def accepted(r, x):
            assert r["order"] == (1 if r["step"] == 1 else 2)
            assert r["step_rel"] <= c["picard_rtol"] and r["worst_linear"] <= c["linear_tol"]
            assert r["coarse_builds"] == min(2, r["step"])
            assert x[3, 0] == 0
            states.append(x.copy())
            rows.append(r)

        run.run(c, cpu, tmp / "bdf2", lib, accepted)
        assert len(rows) == 5
        series_checks(tmp / "bdf2", c, [0, 2, 4, 5], vtk)
        for i, r in enumerate(rows, 1):
            old = states[i - 1]
            older = states[i - 2] if i >= 2 else None
            r0 = direct_residual(c, m, a, old, old, older)
            end = direct_residual(c, m, a, states[i], old, older)
            print(f"Step {i} independent {end/r0:.5e} native {r['step_rel']:.5e}")
            assert np.isclose(r0, r["step_r0"], rtol=0.0002)
            assert abs(end / r0 - r["step_rel"]) < 3e-5
            if i == 2:
                assert direct_residual(c, m, a, states[i], old) / r0 > 0.05
        # A BDF1 control must agree at startup but advance differently thereafter.
        base = []
        run.run(
            dict(c, order=1, steps=2), cpu, tmp / "bdf1", lib, lambda r, x: base.append(x.copy())
        )
        assert np.allclose(base[0][:3], states[1][:3], rtol=1e-5, atol=1e-5)
        assert np.linalg.norm(base[1][:3] - states[2][:3]) > 1e-4
        assert json.loads((tmp / "bdf1/status.json").read_text())["step"] == 2
        series_checks(tmp / "bdf1", c, [0, 2], vtk)
        try:
            run.run(
                dict(c, steps=1, picard=1, picard_rtol=1e-10, linear_tol=0.05),
                cpu,
                tmp / "rejection",
                lib,
            )
        except RuntimeError as e:
            assert "step not accepted" in str(e)
        else:
            raise AssertionError("step was accepted at cap")
        series_checks(tmp / "rejection", c, [0], vtk)
        assert not (tmp / "rejection/history.csv").read_text()
        assert json.loads((tmp / "rejection/status.json").read_text())["status"] == "Failed"
    print(
        "PASS   mesh, periodicity, BDF history, nonlinear residual, AMG refresh, rejection, VTU/PVD"
        + (" and VTK readback" if vtk else "")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--vtk", action="store_true")
    p.add_argument("--grid", type=int, choices=(16, 32, 64), default=16)
    p.add_argument("--split", action="store_true", help="check the 32³ mesh pair only")
    args = p.parse_args()
    if args.split:
        check_split()
    else:
        check(args.gpu, args.vtk, args.grid)
