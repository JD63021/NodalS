"""One-time, rank-independent NodalS mesh/BC processing and partition I/O."""
from pathlib import Path
import json
import os
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "build/cpu_mpi"
sys.path.insert(0, str(ROOT))
from formulation import formulation_mode, formulation_settings
from wall_distance import evaluate

PHYSICAL = ("nu", "inlet_speed", "inlet_k", "inlet_tau", "bf3", "graddiv", "supg", "pspg")


def validate(c):
    if c.setdefault("partition", "weighted") not in ("weighted", "planes"):
        raise ValueError("partition must be weighted or planes")
    c.setdefault("momentum_refresh_every", 1)
    if c.setdefault("sweep_order", "colored") not in ("local", "colored"):
        raise ValueError("sweep_order must be local or colored")
    if c.setdefault("scalar_solver", "bicgstab") not in ("fgs-fixed", "bicgstab"):
        raise ValueError("scalar_solver must be fgs-fixed or bicgstab")
    if type(c.setdefault("amg_refresh_fine", False)) is not bool:
        raise ValueError("amg_refresh_fine must be boolean")
    if c["scalar_solver"] == "fgs-fixed":
        for key in ("k_sweeps", "tau_sweeps"):
            if type(c.get(key)) is not int or c[key] < 1:
                raise ValueError(f"Invalid {key}")
        # The Krylov controls are inactive in fixed-sweep mode.
        c.setdefault("scalar_maxiter", 150)
        c.setdefault("scalar_rtol", .001)
    for key, value in dict(bf3=True, bf3_precision="full32", momentum_mode="coupled",
                           fast_interior=2, optimized_quadrature=True, simple_maxiter=1,
                           compact_segregated=False, schur_approximation="block_A",
                           scalar_reconstruction="direct", wall_profile="split",
                           amg_smoother="l1jacobi", amg_refresh="cached").items():
        if c.setdefault(key, value) != value:
            raise ValueError(f"MPI requires {key}={value!r}")
    for key in ("outer_maxiter", "report_every", "momentum_sweeps", "momentum_refresh_every", "pressure_maxiter",
                "scalar_maxiter", "amg_sweeps", "amg_rebuild_every", "ranks",
                "checkpoint_every", "vtu_every"):
        if type(c[key]) is not int or c[key] < (0 if key in ("checkpoint_every", "vtu_every") else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("relaxation", "flow_relaxation", "momentum_damping", "pressure_relaxation",
                "amg_l1_omega", "outer_rtol", "pressure_rtol", "scalar_rtol"):
        if not 0 < c[key] <= 1:
            raise ValueError(f"Invalid {key}")
    for key in ("nu", "inlet_k", "inlet_tau", "pspg"):
        if not np.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(f"Invalid {key}")
    for key in ("graddiv", "supg"):
        if not np.isfinite(c[key]) or c[key] < 0:
            raise ValueError(f"Invalid {key}")
    if c.get("global_rtol") is not None and not 0 < c["global_rtol"] <= 1:
        raise ValueError("Invalid global_rtol")
    formulation_mode(c)


def exterior(e):
    local = np.array([[1,2,3], [0,2,3], [0,1,3], [0,1,2]])
    keys = np.sort(e[:, local].reshape(-1, 3), axis=1)
    order = np.lexsort(keys.T[::-1])
    keys = keys[order]
    same = np.all(keys[1:] == keys[:-1], axis=1)
    if np.any(same[1:] & same[:-1]):
        raise ValueError("Nonmanifold face")
    single = ~(np.r_[False, same] | np.r_[same, False])
    idx = order[single]
    return keys[single], idx // 4, idx % 4


def classify(mesh, faces, x):
    if mesh is None:
        return np.where((x[faces, 0] == 0).all(1), 1,
                        np.where((x[faces, 0] == 4).all(1), 2, 0))
    def keys(f):
        f = np.ascontiguousarray(np.sort(f, axis=1), dtype=np.int32)
        return f.view([("a","i4"), ("b","i4"), ("c","i4")]).ravel()
    tags = np.full(len(faces), -1, np.int32)
    all_keys = keys(faces)
    for i, name in enumerate(("wall_faces", "inlet_faces", "outlet_faces")):
        group = mesh[name]
        if (group.ndim != 2 or group.shape[1] != 3 or group.dtype.kind not in "iu"
                or not len(group) or group.max() >= len(x) or group.min() < 0):
            raise ValueError(f"Invalid {name}")
        k = keys(group)
        j = np.searchsorted(all_keys, k)
        if (np.any(j >= len(tags)) or np.any(all_keys[j] != k)
                or np.any(tags[j] >= 0) or len(np.unique(j)) != len(j)):
            raise ValueError(f"Invalid or duplicate {name}")
        tags[j] = i
    if np.any(tags < 0):
        raise ValueError("Untagged exterior face. Only wall, inlet and outlet are supported.")
    return tags


def bisect(x, e, mask, ranks, partition="weighted"):
    # Recursive coordinate bisection. Count the extra work of BF3 wall cells.
    work = np.bincount(e.ravel(), weights=np.repeat(1.+5.*(mask != 0), 4), minlength=len(x))
    owner = np.empty(len(x), np.int32)
    def split(ids, first, nr):
        if nr == 1:
            owner[ids] = first
            return
        xyz = x[ids]
        axis = np.argmax(np.ptp(xyz, axis=0))
        if partition == "planes":
            # In a tensor grid the number of planes is a better proxy for
            # the cut surface in mesh edges than graded physical lengths.
            planes = [len(np.unique(a)) for a in xyz.T]
            if planes[0]*planes[1]*planes[2] == len(ids):
                axis = int(np.argmax(planes))
        ids = ids[np.argsort(xyz[:,axis], kind="stable")]
        weights = np.cumsum(work[ids])
        left = nr//2
        target = weights[-1]*left/nr
        mid = np.searchsorted(weights, target)+1
        mid = np.clip(mid, left, len(ids)-(nr-left))
        if partition == "planes":
            # Do not split a layer of nodes unless the nearest full cut
            # overloads a child by more than 5% or leaves too few owners.
            coords = x[ids,axis]
            cuts = np.flatnonzero(coords[1:] != coords[:-1])+1
            cuts = cuts[(cuts >= left) & (cuts <= len(ids)-(nr-left))]
            if len(cuts):
                cost = np.abs(weights[cuts-1]-target)
                best = int(cost.argmin())
                if cost[best] <= 0.05*min(target,weights[-1]-target):
                    mid = cuts[best]
        split(ids[:mid], first, left)
        split(ids[mid:], first+left, nr-left)
    split(np.arange(len(x)), 0, ranks)
    return owner


def coloring(e, inlet):
    # Greedy global order only needs the lower-numbered endpoint of each
    # tetrahedron edge. Shared edges may repeat without changing the set.
    n = len(inlet)
    nodes = np.sort(e, axis=1)
    hi, lo = np.tril_indices(4, k=-1)
    rows = nodes[:, hi].ravel()
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(rows, minlength=n), out=offsets[1:])
    neighbors = nodes[:, lo].ravel()[np.argsort(rows, kind="stable")]
    col = np.full(n, -1, np.int32)
    for i in np.flatnonzero(~inlet):
        used = set(col[neighbors[offsets[i]:offsets[i+1]]])
        j = 0
        while j in used:
            j += 1
        col[i] = j
    return col


class Case:
    def __init__(self, cfg):
        self.cfg = cfg
        self.source = 0
        self.pipe = [0.]*5
        self.form = formulation_mode(cfg)
        if cfg.get("mesh"):
            with np.load(cfg["mesh"], allow_pickle=False) as mesh:
                self.load(mesh)
        else:
            self.load(None)

    def load(self, mesh):
        c = self.cfg
        if mesh is None:
            sys.path.insert(0, str(ROOT/"tests"))
            from audit_cpu_omp_m1 import mesh as channel
            nx, ny, nz = c["channel"]
            if min(nx,ny,nz) < 2 or c["grading"] < 1:
                raise ValueError("Invalid channel dimensions or grading")
            x, cells = channel(nx, ny, nz, c["grading"])
            e = cells[:, :4]
        else:
            x, e = mesh["X"], mesh["E"]
        n = len(x)
        if (x.shape != (n,3) or not np.isfinite(x).all() or e.ndim != 2 or e.shape[1] != 4
                or not len(e) or e.dtype.kind not in "iu" or e.min() < 0 or e.max() >= n
                or c["ranks"] > n or n >= 2**31//8 or len(e) >= 2**31//27):
            raise ValueError("Invalid mesh dimensions, connectivity or rank count")
        self.x = x = np.ascontiguousarray(x, dtype=np.float64)
        self.e = e = np.ascontiguousarray(e, dtype=np.int32)
        for first in range(0, len(e), 65536):
            part = e[first:first+65536]
            det = np.linalg.det(x[part[:,1:]] - x[part[:,:1]])
            if np.any(det == 0) or not np.isfinite(det).all():
                raise ValueError("Degenerate tetrahedron")
            part[det<0,1:3] = part[det<0,1:3][:,::-1]
        faces, owner, opp = exterior(e)
        tags = classify(mesh, faces, x)
        self.wf = faces[tags==0]
        self.we, self.wo = owner[tags==0], opp[tags==0]
        self.mask = np.zeros(len(e), np.int32)
        np.bitwise_or.at(self.mask, self.we, 1 << self.wo)
        self.wall = np.zeros(n, bool)
        self.wall[self.wf] = True
        self.inlet = inlet = np.zeros(n, bool)
        inlet[faces[tags==1]] = True
        a,b,d = x[faces].transpose(1,0,2)
        area_vec = .5*np.cross(b-a,d-a)
        inward = x[e[owner,opp]]-a
        area_vec[np.einsum("ij,ij->i",inward,area_vec)>0] *= -1
        area = np.linalg.norm(area_vec,axis=1)
        self.wn = area_vec[tags==0]/area[tags==0,None]
        self.ports = np.zeros((n,2,4))
        for port in (1,2):
            select = tags == port
            value = np.column_stack((area_vec[select],area[select]))/3
            for j in range(3):
                np.add.at(self.ports[:,port-1,:], faces[select,j], value)
        u = np.zeros((n,3))
        if mesh is None:
            u[:,0] = 1.
        else:
            u[:] = mesh["initial_velocity"]
            u[inlet] = mesh["inlet_velocity"][inlet]
        if "inlet_speed" in c:
            direction = mesh["inlet_direction"] if mesh is not None else np.array([1.,0.,0.])
            u[inlet] = c["inlet_speed"]*direction
        self.physical = {key:c.get(key) for key in PHYSICAL}
        self.sections = None
        if c.get("pipe50_diagnostics"):
            if mesh is None:
                raise ValueError("Pipe diagnostics require a pipe mesh with section metadata")
            keys = ("section_nodes","section_tri","section_area","section_s","axis","diameter")
            self.sections = ids,tri,area,s,axis,diameter = [mesh[key] for key in keys]
            origin = float(x[ids[0]].mean(0) @ axis)
            length = float(s[-1]-s[0])
            if length <= 0 or not np.isclose(np.linalg.norm(axis),1.) or diameter <= 0:
                raise ValueError("Invalid pipe axis, length or diameter")
            self.pipe = [origin,length,*axis]
        self.fields = np.zeros((n,7))
        self.fields[:,:3] = u
        self.fields[:,4:6] = [c["inlet_k"], c["inlet_tau"]]
        if c.get("restart_checkpoint"):
            with np.load(c["restart_checkpoint"], allow_pickle=False) as cp:
                if not np.array_equal(cp["X"],x) or not np.array_equal(cp["E"],e):
                    raise ValueError("Restart mesh mismatch")
                for key, settings in (("physical_settings",self.physical),
                                      ("formulation_settings",formulation_settings(c))):
                    if key in cp and json.loads(str(cp[key])) != settings:
                        raise ValueError(f"Restart {key} mismatch")
                self.fields[:] = np.column_stack([cp[k] for k in ("u","p","k","tau","nut")])
                self.source = int(cp["it"])
        elif c.get("initialization") == "potential":
            with np.load(c["potential_initial_file"]) as initial:
                self.fields[:,:3] = initial["u"]
        if (not np.array_equal(self.fields[inlet,:3],u[inlet]) or not np.isfinite(self.fields).all()
                or np.any(self.fields[:,4:6]<=0) or np.any(self.fields[:,6]<0)):
            raise ValueError("Invalid initial fields or inlet mismatch")

    def prepare(self, tmp):
        c = self.cfg
        nr = c["ranks"]
        n, e = len(self.x), self.e
        os.environ["NODALS_CPU_OMP_LIBDIR"] = str(LIB)
        dist, offsets, _ = evaluate(self.x, e, self.wf, self.mask, threads=nr,
                                    packed=True, formulation=self.form)
        owner = bisect(self.x, e, self.mask, nr, c.get("partition","weighted"))
        # A single group visits all free rows in original mesh order. Only
        # the colored scheme needs a conflict-free graph across ranks.
        colors = (-self.inlet.astype(np.int32) if c["sweep_order"] == "local"
                  else coloring(e, self.inlet))
        self.perm = np.argsort(owner, kind="stable")
        gid = np.empty(n,np.int32)
        gid[self.perm] = np.arange(n)
        self.parts = []
        # Bin incident cells once. Keep their original order on every rank.
        peers = np.sort(owner[e],axis=1)
        row, j = np.nonzero(np.column_stack((np.ones(len(e),bool), np.diff(peers,axis=1)!=0)))
        bins = peers[row,j]
        cells = row[np.argsort(bins,kind="stable")]
        cuts = np.r_[0,np.cumsum(np.bincount(bins,minlength=nr))]
        ids = np.empty(n,np.int32)
        for rank in range(nr):
            incident = cells[cuts[rank]:cuts[rank+1]]
            nodes = np.unique(e[incident])
            owned = nodes[owner[nodes]==rank]
            ghosts = nodes[owner[nodes]!=rank]
            loc = np.r_[owned, ghosts[np.argsort(gid[ghosts])]]
            ids[loc] = np.arange(len(loc))
            local = np.column_stack((ids[e[incident]],self.mask[incident]))
            lengths = np.where(self.mask[incident]!=0,27,4)
            ptr = np.r_[0,np.cumsum(lengths)]
            idx = np.arange(ptr[-1])+np.repeat(offsets[incident]-ptr[:-1],lengths)
            header = [19052,nr,len(owned),len(loc),len(local),len(idx),int(colors.max())+1]
            self.parts.append(dict(owned=len(owned), ghosts=len(ghosts), tets=len(local)))
            with (tmp/f"rank{rank}").open("wb") as f:
                for v in (header,gid[loc],owned,colors[loc],self.inlet[loc],self.wall[loc]):
                    np.asarray(v,dtype=np.int32).tofile(f)
                self.x[loc].tofile(f)
                local.astype(np.int32,copy=False).tofile(f)
                ptr.astype(np.int32).tofile(f)
                dist[idx].tofile(f)
                self.ports[owned].tofile(f)
                self.fields[loc].T.tofile(f)
        fgs = c["scalar_solver"] == "fgs-fixed"
        values = ["MPI3", int(c["sweep_order"] == "local"),
                  c["k_sweeps"] if fgs else 0, c["tau_sweeps"] if fgs else 0,
                  int(c["amg_refresh_fine"]),c["momentum_refresh_every"],
                  c["outer_maxiter"],int(c["fixed_iterations"]),c["momentum_sweeps"],
                  c["pressure_maxiter"],c["scalar_maxiter"],c["amg_rebuild_every"],
                  c["amg_sweeps"],c["report_every"],c["checkpoint_every"],c["vtu_every"],
                  int(bool(c.get("restart_checkpoint"))),c["relaxation"],c["flow_relaxation"],
                  c["momentum_damping"],c["pressure_relaxation"],c["pressure_rtol"],
                  c["scalar_rtol"],c["outer_rtol"],c.get("global_rtol") or -1,
                  c["amg_l1_omega"],c["nu"],c["graddiv"],c["supg"],c["pspg"],self.form,*self.pipe]
        (tmp/"config").write_text(" ".join(map(str,values))+"\n")

    def pipe_metrics(self, row, u, p):
        """Pressure slope, quarter drops and section flux from the saved state."""
        ids,tri,area,s,axis,diameter = self.sections
        ub = -row["inlet_flux"]/area.sum()
        pressure = np.average(p[ids][:,tri].mean(2),axis=1,weights=area)
        speed = np.average((u@axis)[ids][:,tri].mean(2),axis=1,weights=area)
        z = s-s[0]
        length = z[-1]
        mid = (z>=.4*length) & (z<=.8*length)
        if mid.sum()<2:
            raise ValueError("Need two or more developed pressure stations")
        scale = 2*float(diameter)/ub**2
        fp = -scale*np.polyfit(z[mid],pressure[mid],1)[0]
        re = ub*float(diameter)/self.cfg["nu"]
        moody = .02
        for _ in range(50):
            moody = 1/(-2*np.log10(2.51/(re*np.sqrt(moody))))**2
        quarters = np.interp(np.linspace(0.,length,5),z,pressure)
        fq = -scale*np.diff(quarters)/(.25*length)
        row.update(Re=float(re), moody=float(moody), f_pressure=float(fp),
                   pmean=pressure.tolist(), bulk=speed.tolist(),
                   section_flux_error_pct=float(100*np.max(np.abs(speed/ub-1))),
                   quarter_moody_pct=(100*(fq/moody-1)).tolist(),
                   developed_moody_pct=float(100*(fp/moody-1)),
                   whole_moody_pct=float(100*(scale*row["dp"]/length/moody-1)),
                   wall_friction_error_pct=float(100*(row["f_wall"]/moody-1)))
        if all(f"f_wall_q{j}" in row for j in range(1,5)):
            row["quarter_wall_moody_pct"] = [float(100*(row[f"f_wall_q{j}"]/moody-1))
                                            for j in range(1,5)]
