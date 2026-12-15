"""Named single-region SST patches; legacy cases remain unchanged."""
import numpy as np


def _keys(f):
    a = np.asarray(f)
    if a.ndim != 2 or a.shape[1] != 3 or a.dtype.kind not in 'iu':
        raise ValueError('Expected integer triangular face array')
    keys = [tuple(r) for r in np.sort(a, axis=1)]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate patch faces')
    return set(keys)


class Ports:
    """Independent velocity and turbulence inlets; independent natural outlet traction."""
    def __init__(self, cfg, mesh, X, E, faces, owner, tags):
        self.cfg = cfg
        self.X = X
        self.groups = {}
        self.inlets = {}
        self.outlets = {}
        self.walls = {}
        self.general = 'boundaries' in cfg
        self.laminar = cfg.get('flow_model') == 'laminar'
        mapping = cfg.get('boundaries', {})
        if not isinstance(mapping, dict):
            raise ValueError('boundaries must be an object')
        if self.general and not mapping:
            raise ValueError('boundaries cannot be empty')
        kinds = {'velocity_inlet': (1, 'inlet_patch_', self.inlets),
                 'pressure_outlet': (2, 'outlet_patch_', self.outlets),
                 'wall_function': (0, 'patch_', self.walls),
                 'slip': (0, 'patch_', self.walls),
                 'no_slip': (0, 'patch_', self.walls)}
        if self.laminar:
            kinds.pop('wall_function');kinds.pop('slip')
        else:
            kinds.pop('no_slip')
        index = {tuple(f): i for i, f in enumerate(np.sort(faces, axis=1))}
        used = set()
        if self.general:
            for name, bc in mapping.items():
                if not isinstance(name, str) or not name or not isinstance(bc, dict) or bc.get('type') not in kinds:
                    raise ValueError('Invalid boundary definition: ' + str(name))
                tag, prefix, group = kinds[bc['type']]
                key = prefix + name
                if key not in mesh:
                    raise ValueError('Missing mesh patch ' + key)
                keys = _keys(mesh[key])
                if not keys or keys & used or any(k not in index or tags[index[k]] != tag for k in keys):
                    raise ValueError('Empty, overlapping or incorrectly typed patch ' + name)
                used.update(keys)
                group[name] = np.array([index[k] for k in sorted(keys)], dtype=int)
                if tag == 2 and not np.isfinite(float(bc.get('pressure_Pa', 0.))):
                    raise ValueError('Nonfinite outlet pressure: ' + name)
            if used != set(index):
                raise ValueError('Named patches must partition the complete exterior')
            physical = _keys(mesh['traction_faces']) if 'traction_faces' in mesh else _keys(mesh['wall_faces'])
            turbulence = _keys(mesh['turbulence_wall_faces']) if 'turbulence_wall_faces' in mesh else physical
            for name, ids in self.walls.items():
                keys = _keys(faces[ids])
                is_slip = mapping[name]['type'] == 'slip'
                if (keys & physical if is_slip else keys - physical) or (keys & turbulence if is_slip else keys - turbulence):
                    raise ValueError('Wall policy differs from mesh traction/turbulence masks: ' + name)
        else:
            self.inlets['inlet'] = np.flatnonzero(tags == 1)
            self.outlets['outlet'] = np.flatnonzero(tags == 2)
        for name, ids in {**self.inlets, **self.outlets}.items():
            f = faces[ids]
            a, b, c = X[f].transpose(1, 0, 2)
            cross = np.cross(b-a, c-a)
            norm = np.linalg.norm(cross, axis=1)
            if np.any(norm <= 0):
                raise ValueError('Degenerate port face')
            normal = cross / norm[:, None]
            delta = X[f].mean(1) - X[E[owner[ids]]].mean(1)
            normal *= np.sign(np.einsum('ij,ij->i', normal, delta))[:, None]
            self.groups[name] = (f, norm/2, normal)

    def inlet_values(self, velocity, k, scalar, direct_omega=False):
        """Return nodal values, without changing unspecified interior values."""
        v = np.array(velocity, copy=True)
        kb = np.full(len(v), k, dtype=float)
        sb = np.full(len(v), scalar, dtype=float)
        if not self.general:
            return v, kb, sb
        seen = np.zeros(len(v), dtype=bool)
        for name in self.inlets:
            bc = self.cfg['boundaries'][name]
            nodes = np.unique(self.groups[name][0])
            u = np.asarray(bc['velocity'], dtype=float)
            ki, om = (1., 1.) if self.laminar else (float(bc['k']), float(bc['omega']))
            if u.shape != (3,) or not np.isfinite(u).all() or not np.isfinite([ki, om]).all() or min(ki, om) <= 0:
                raise ValueError('Invalid inlet velocity/k/omega: ' + name)
            si = om if direct_omega else 1./om
            same = seen[nodes]
            ids = nodes[same]
            if not (np.allclose(v[ids], u, rtol=0, atol=1e-12) and np.allclose(kb[ids], ki, rtol=0, atol=1e-12) and np.allclose(sb[ids], si, rtol=0, atol=1e-12)):
                raise ValueError('Conflicting inlet data on shared nodes: ' + name)
            v[nodes], kb[nodes], sb[nodes], seen[nodes] = u, ki, si, True
        return v, kb, sb

    def pressure_rhs(self, rho, unit=False):
        """Natural total traction -p_out*n; kinematic units; component-major DOFs."""
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError('Density must be positive')
        rhs = np.zeros_like(self.X)
        for name in self.outlets:
            f, a, n = self.groups[name]
            p = 1. if unit else float(self.cfg.get('boundaries', {}).get(name, {}).get('pressure_Pa', 0.))/rho
            np.add.at(rhs, f.ravel(), np.repeat((-p*a/3)[:,None]*n, 3, axis=0))
        return rhs.T.ravel()

    def diagnostics(self, U, P, rho):
        result = {}
        for name, (f, area, normal) in self.groups.items():
            q = area*np.einsum('ij,ij->i', U[f].mean(1), normal)
            p = P[f].mean(1)
            net = float(q.sum())
            back = float(np.maximum(q, 0).sum() if name in self.inlets else -np.minimum(q, 0).sum())
            result[name] = dict(flow_m3_s=net, pressure_Pa=float(rho*np.average(p, weights=area)), reverse_flow_m3_s=back)
        return result
