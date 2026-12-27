"""P1 quadrature, cell gradients, binary VTU and cumulative PVD publication."""

import base64
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
from scipy.sparse import csr_matrix, diags


def publish(path, payload):
    """Readers see the old complete file or the new complete file."""
    tmp = path.with_name("." + path.name + ".tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class Diagnostics:
    def __init__(self, a, nu):
        xyz, tet, self.dof = a[0].astype(float), a[2], a[16]
        conn = self.dof[tet]
        n = a[17].shape[1]
        edges = xyz[tet[:, 1:]] - xyz[tet[:, :1]]
        vol = np.linalg.det(edges) / 6
        if vol.min() <= 0:
            raise ValueError("invalid cell orientation")
        self.vol = vol / vol.sum()
        self.nu = nu
        g = np.linalg.inv(edges)
        g = np.concatenate([-g.sum(2, keepdims=True), g], axis=2)
        self.grad = csr_matrix(
            (
                g.ravel().copy(),
                np.repeat(conn, 3, axis=0).ravel(),
                np.arange(0, 12 * len(tet) + 1, 4),
            ),
            shape=(3 * len(tet), n),
        )
        # On a fixed, triply periodic mesh the integrated curl norm squared
        # is the integrated full gradient norm squared minus the divergence
        # norm squared. Cache the scalar stiffness and cell divergence maps.
        self.grad.eliminate_zeros()
        self.stiffness = (self.grad.T @ diags(np.repeat(self.vol, 3)) @ self.grad).tocsr()
        self.stiffness.eliminate_zeros()
        ids = conn[:, None, :] + n * np.arange(3, dtype=np.int32)[None, :, None]
        self.divergence = csr_matrix(
            (g.ravel().copy(), ids.ravel(), np.arange(0, 12 * len(tet) + 1, 12)),
            shape=(len(tet), 3 * n),
        )
        self.divergence.eliminate_zeros()
        # Exact consistent P1 mass divided by total volume, including periodic identification.
        row = np.repeat(conn, 4, axis=1).ravel()
        col = np.tile(conn, (1, 4)).ravel()
        self.mass = csr_matrix(
            (np.repeat(self.vol / 20, 16) * (1.0 + (row == col)), (row, col)), shape=(n, n)
        )
        self.mean = csr_matrix(
            (np.repeat(vol, 4), (conn.ravel(), np.repeat(np.arange(len(tet)), 4))),
            shape=(n, len(tet)),
        )
        self.mean.data /= np.repeat(
            np.asarray(self.mean.sum(axis=1)).ravel(), np.diff(self.mean.indptr)
        )

    def evaluate(self, state, visual=False):
        v = state[:3].T
        energy = 0.5 * np.sum(v * (self.mass @ v))
        if not visual:
            grad2 = np.sum(v * (self.stiffness @ v))
            div = self.divergence @ state[:3].ravel()
            div2 = np.sum(self.vol * div**2)
            return (
                dict(
                    energy=energy,
                    enstrophy=0.5 * (grad2 - div2),
                    viscous=self.nu * (grad2 + div2 / 3),
                    div_rms=np.sqrt(div2),
                    max_speed=np.sqrt(np.max(np.sum(v * v, axis=1))),
                ),
                None,
            )
        # G[e,d,a] = partial_d u_a
        G = (self.grad @ v).reshape(-1, 3, 3)
        div = G[:, 0, 0] + G[:, 1, 1] + G[:, 2, 2]
        curl = np.column_stack(
            (G[:, 1, 2] - G[:, 2, 1], G[:, 2, 0] - G[:, 0, 2], G[:, 0, 1] - G[:, 1, 0])
        )
        enstrophy = 0.5 * np.einsum("i,ij,ij->", self.vol, curl, curl)
        div2 = np.sum(self.vol * div**2)
        # Exact physical dissipation in the deviatoric weak form on this P1 field.
        strain2 = 0.5 * (np.einsum("ijk,ijk->i", G, G) + np.einsum("ijk,ikj->i", G, G))
        visc = 2 * self.nu * np.sum(self.vol * (strain2 - div**2 / 3))
        stats = dict(
            energy=energy,
            enstrophy=enstrophy,
            viscous=visc,
            div_rms=np.sqrt(div2),
            max_speed=np.sqrt(np.max(np.sum(v * v, axis=1))),
        )
        w = self.mean @ curl
        q = -0.5 * np.einsum("ijk,ikj->i", G, G)
        nodes = dict(
            U=v,
            p=state[3],
            speed=np.linalg.norm(v, axis=1),
            vorticity=w,
            vorticity_mag=np.linalg.norm(w, axis=1),
            Q=self.mean @ q,
        )
        cells = dict(vorticity_cell=curl, Q_cell=q, div_U=div)
        return stats, ({key: arr[self.dof] for key, arr in nodes.items()}, cells)


def array(name, a, dtype="<f4"):
    a = np.ascontiguousarray(a, dtype=dtype)
    code = {"<f4": "Float32", "<f8": "Float64", "<i4": "Int32", "u1": "UInt8"}[dtype]
    components = 1 if a.ndim == 1 else a.shape[1]
    raw = struct.pack("<I", a.nbytes) + a.tobytes()
    return (
        f'<DataArray type="{code}" Name="{name}" NumberOfComponents="{components}" format="binary">'.encode()
        + base64.b64encode(raw)
        + b"</DataArray>\n"
    )


class Series:
    def __init__(self, folder, arrays, c):
        self.root = Path(folder)
        self.dt = c["dt"]
        self.every = c["pvd_every"]
        self.frames = []
        self.last_index = -1
        for part in ("vtu", "pvd"):
            (self.root / part).mkdir()
        xyz, tet = arrays[0], arrays[2]
        self.piece = f'<Piece NumberOfPoints="{len(xyz)}" NumberOfCells="{len(tet)}">\n'.encode()
        self.tail = (
            b"<Points>"
            + array("Points", xyz)
            + b"</Points>\n<Cells>\n"
            + array("connectivity", tet.ravel(), "<i4")
            + array("offsets", 4 * np.arange(1, len(tet) + 1), "<i4")
            + array("types", np.full(len(tet), 10), "u1")
            + b"</Cells>\n</Piece></UnstructuredGrid></VTKFile>\n"
        )

    def add(self, step, fields):
        if self.frames and step <= self.frames[-1][0]:
            raise ValueError("non-monotone VTU sequence")
        nodes, cells = fields
        name = f"vtu/tgv_{step:07d}.vtu"
        time = step * self.dt
        content = [
            b'<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt32">\n<UnstructuredGrid>\n',
            b'<FieldData><DataArray type="Float64" Name="TimeValue" NumberOfTuples="1" format="ascii">'
            + repr(time).encode()
            + b"</DataArray></FieldData>\n",
            self.piece,
            b'<PointData Vectors="U" Scalars="vorticity_mag">\n',
        ]
        content.extend(array(k, v) for k, v in nodes.items())
        content.append(b"</PointData>\n<CellData>\n")
        content.extend(array(k, v) for k, v in cells.items())
        content.extend([b"</CellData>\n", self.tail])
        publish(self.root / name, b"".join(content))
        self.frames.append((step, name))
        # Frame zero is immediately viewable and does not consume an interval.
        if (len(self.frames) - 1) % self.every == 0:
            self.flush()

    def flush(self):
        if not self.frames or self.last_index == self.frames[-1][0]:
            return
        last = self.frames[-1][0]
        for dest, prefix in (
            (self.root / "pvd" / f"through_{last:07d}.pvd", "../"),
            (self.root / "tgv.pvd", ""),
        ):
            vtk = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
            collection = ET.SubElement(vtk, "Collection")
            for step, file in self.frames:
                ET.SubElement(
                    collection,
                    "DataSet",
                    timestep=repr(step * self.dt),
                    group="",
                    part="0",
                    file=prefix + file,
                )
            publish(dest, ET.tostring(vtk, encoding="utf-8", xml_declaration=True))
        self.last_index = last
        print(f"PVD through step {last} | {len(self.frames)} frames", flush=True)
