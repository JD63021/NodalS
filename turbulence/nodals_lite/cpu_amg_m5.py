"""CPU-only periodic cached SA-AMG with optional L1 Jacobi.
No native or GPU code changes. The actual Schur operator is NOT modified.
"""
import json
import time
from pathlib import Path
import numpy as np


def periodic_cached_amg(base, cfg, event_path):
    interval = int(cfg.get('amg_rebuild_every', 10))
    smoother = cfg.get('amg_smoother', 'l1jacobi')
    omega = float(cfg.get('amg_l1_omega', 1.0))
    if interval < 1:
        raise ValueError('amg_rebuild_every must be positive (1 = refresh every call)')
    if smoother not in ('jacobi', 'l1jacobi'):
        raise ValueError('CPU M5 supports jacobi or l1jacobi')
    if not 0 < omega <= 1:
        raise ValueError('amg_l1_omega must be in (0,1]')
    event_path = Path(event_path)

    class PeriodicCachedAMG(base):
        def __init__(self, S, lib, msg):
            self.calls = 1
            self.last_refresh = 1
            t = time.perf_counter()
            # Own the fine matrix too; no alias to the newly assembled Schur.
            super().__init__(S.copy(), lib, msg)
            self._set_smoother()
            self._record('build', time.perf_counter() - t)

        def _set_smoother(self):
            if smoother == 'l1jacobi':
                D = []
                for A in self.A:
                    diag = A.diagonal()
                    row_l1 = np.asarray(abs(A).sum(axis=1)).ravel()
                    if (not np.all(np.isfinite(row_l1)) or
                        not np.all(np.isfinite(diag)) or np.any(diag <= 0) or
                        np.any(row_l1 <= 0)):
                        raise RuntimeError('L1 Jacobi requires positive finite diagonal and row norms')
                    D.append(omega / row_l1)
                self.D = D
            # For jacobi retain base class's original conservative weights.

        def _record(self, action, seconds):
            record = dict(call=self.calls, action=action, last_refresh=self.last_refresh,
                          age=self.calls-self.last_refresh, seconds=seconds,
                          smoother=smoother, interval=interval,
                          levels=[int(a.shape[0]) for a in self.A],
                          nnz=[int(a.nnz) for a in self.A])
            with event_path.open('a') as f:
                f.write(json.dumps(record)+'\n')
            if action != 'reuse':
                print('CPU_AMG_M5 call=%d action=%s smoother=%s seconds=%.6f levels=%s' %
                      (self.calls, action, smoother, seconds, record['levels']), flush=True)

        def update(self, S):
            self.calls += 1
            if S.shape != self.A[0].shape:
                raise RuntimeError('AMG shape changed during fixed-mesh calculation')
            if (self.calls - 1) % interval == 0:
                t = time.perf_counter()
                # CachedAMG.update reuses P/R and refreshes every Galerkin level.
                super().update(S.copy())
                self._set_smoother()
                self.last_refresh = self.calls
                self._record('numeric_refresh', time.perf_counter()-t)
            else:
                # Important: do not assign S to self.A[0], do not recompute D,
                # do not modify P/R/coarse inverse. Zero stale timing counters.
                self.symbolic_seconds = 0.
                self.numeric_seconds = 0.
                self.native_peak = 0.
                self._record('reuse', 0.)

    return PeriodicCachedAMG
