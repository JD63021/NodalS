"""Generic BF3 wall patch force recovery using existing invariant face reaction."""
import numpy as np
from a5_reaction import topology, evaluate


class PatchForces:
    def __init__(self, X, E, wf, patch_ids, patch_names, cfg):
        self.X, self.E, self.wf = X, E, wf
        self.owners, self.inv, self.opp, self.mask = topology(E, wf)
        self.groups = {name: np.flatnonzero(patch_ids == j)
                       for j, name in enumerate(patch_names)
                       if cfg['boundaries'][name].get('monitor_traction', True)}
        self.selected = np.sort(np.concatenate(list(self.groups.values()))) if self.groups else np.empty(0, int)

    def evaluate(self, cfg, U, P, nut, states, sampling):
        if not len(self.selected):
            return {}
        if states.shape != (len(self.wf), 8) or sampling.shape != (len(self.wf), 9):
            raise ValueError('Patch force state/face order mismatch')
        selected = self.selected
        owners = np.unique(self.inv[selected])
        out = {}
        for start in range(0, len(owners), 512):
            ids = owners[start:start+512]
            e = self.E[self.owners[ids]]
            d = evaluate(self.X[e], U[e], P[e], nut[e], self.mask[ids],
                         cfg['nu'], cfg['graddiv'], cfg['supg'])
            s = np.flatnonzero(np.isin(self.inv[selected], ids))
            j = np.searchsorted(ids, self.inv[selected[s]])
            for key in ('normal','area','reaction','direct','stabilization','net','leak'):
                v = d[key]
                if key not in out:
                    out[key] = np.empty((len(selected),)+v.shape[2:])
                out[key][s] = v[j,self.opp[selected[s]]]
        rho = float(cfg.get('density', 1.))
        area, normal = out['area'], out['normal']
        shear = states[selected,5,None]*states[selected,:3]
        result = {}
        for name, faces in self.groups.items():
            idx = np.searchsorted(selected, faces)
            a = area[idx]
            def integrate(v):
                return rho*np.sum(a[:,None]*v[idx], axis=0)
            nr = integrate(out['reaction'][:,None]*normal)
            nd = integrate(out['direct'][:,None]*normal)
            tang = integrate(shear)
            stab = integrate(out['stabilization'][:,None]*normal)
            y = sampling[faces,8]
            result[name] = dict(area_m2=float(a.sum()), normal_reaction_N=nr.tolist(),
                                normal_direct_N=nd.tolist(), applied_shear_N=tang.tolist(),
                                reaction_plus_shear_N=(nr+tang).tolist(),
                                direct_plus_shear_N=(nd+tang).tolist(),
                                stabilization_N=stab.tolist(),
                                mean_wall_shear_Pa=float(rho*np.average(np.linalg.norm(shear[idx],axis=1),weights=a)),
                                centroid_yplus_mean=float(np.average(y,weights=a)),
                                centroid_yplus_max=float(y.max()),
                                net_wall_flux_m3_s=float(np.dot(a,out['net'][idx])),
                                abs_wall_flux_m3_s=float(np.dot(a,out['leak'][idx])))
        return result
