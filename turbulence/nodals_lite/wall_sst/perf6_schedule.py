"""Output policy for the fixed-iteration, resident PERF5 pipe test."""
import ctypes as ct
import math
import time
import numpy as np

STAGES = ('momentum_setup_checks', 'momentum_gs', 'pressure_rhs', 'pcg_amg_vcycle',
          'pcg_schur_spmv', 'pcg_vectors', 'pcg_reductions', 'true_pressure_residual',
          'velocity_pressure_correction', 'simple_final_residuals')


def due(step, interval):
    return interval > 0 and step % interval == 0


class Schedule:
    def __init__(self, cfg, native, steps):
        self.steps = steps
        self.enabled = cfg.get('perf6_schedule', False)
        self.profile = cfg.get('perf6_profile_simple', False)
        self.audit = cfg.get('perf6_verify', False)
        self.physical = cfg.get('diagnostics_enabled', True)
        self.final = cfg.get('final_diagnostics', True)
        self.every = cfg.get('diagnostics_every', 100)
        self.residual = cfg.get('nonlinear_residual_every', 10)
        self.cp = cfg.get('checkpoint_every', 0)
        self.calls, self.copies, self.snapshots, self.reused, self.checks = [], [], [], [], []
        self.read_time = self.snapshot_time = self.audit_time = 0.
        self.buf = np.zeros(len(STAGES), dtype=np.float64)
        if not (self.enabled or self.profile or self.audit):
            return
        if not (cfg.get('fixed_iterations') and cfg.get('fixed_run_outputs')
                and cfg.get('perf5_mode') == 2 and cfg.get('simple_maxiter') == 1
                and cfg.get('wall_sampling') == 'centroid' and steps >= 4):
            raise ValueError('Use the fixed PERF5 C resident pipe configuration for PERF6')
        if any(type(q) is not bool for q in
               (self.enabled,self.profile,self.audit,self.physical,self.final)):
            raise ValueError('PERF6 switches must be true or false')
        if any(type(q) is not int or q < 0 for q in (self.every,self.residual,self.cp)):
            raise ValueError('Output intervals must be non-negative integers')
        lib = native.sol
        lib.simple_perf6_config.argtypes = [ct.c_int,ct.c_void_p,ct.c_int]
        lib.simple_perf6_config.restype = ct.c_int
        lib.simple_perf6_read.argtypes = [ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int]
        lib.simple_perf6_read.restype = ct.c_int
        cap = int(cfg['pressure_maxiter']) if self.profile else 0
        native.check(lib.simple_perf6_config(cap,native.msg,1024))

    def full(self, step):
        if step == self.steps:
            return self.final
        return self.physical and due(step,self.every)

    def checkpoint(self, step):
        return step == self.steps or due(step,self.cp)

    def observe(self, native, cycle):
        if not self.profile:
            return
        t = time.perf_counter()
        native.check(native.sol.simple_perf6_read(self.buf.ctypes.data,len(STAGES),native.msg,1024))
        if not np.isfinite(self.buf).all() or np.min(self.buf)<0:
            raise RuntimeError('Invalid PERF6 stage times')
        cycle['timing'].update(('p6_'+k,float(v)) for k,v in zip(STAGES,self.buf))
        self.read_time += time.perf_counter()-t

    def record(self, row, raw, base, source):
        m,c = map(float,raw)
        if not math.isfinite(m+c) or min(m,c)<0:
            raise RuntimeError('Invalid nonlinear residual')
        if 'nonlinear_mom_abs' in row:
            ref = np.array([row['nonlinear_mom_abs'],row['nonlinear_cont_abs']])
            self.compare(row['it'],ref,(m,c),source)
            return
        row.update(nonlinear_mom_abs=m,nonlinear_cont_abs=c,
                   nonlinear_mom=m/base[0],nonlinear_cont=c/base[1],
                   perf6_residual_source=source)
        print(f"RESIDUAL it={row['it']} mom={m/base[0]:.6e} cont={c/base[1]:.6e} "
              f"mom_abs={m:.6e} cont_abs={c:.6e} source={source}",flush=True)

    def compare(self, step, ref, raw, source):
        ref=np.asarray(ref,dtype=float)
        raw=np.asarray(raw,dtype=float)
        delta=np.abs(raw-ref)
        ok=bool(np.all(np.isfinite(raw)) and np.all(np.isfinite(ref))
                and np.all(delta <= 1e-12 + 1e-6*np.abs(ref)))
        self.checks.append(dict(it=step,source=source,reference=ref.tolist(),
                                computed=raw.tolist(),abs_delta=delta.tolist(),ok=ok))
        if not ok:
            raise RuntimeError('PERF6 updated residual disagreement '+str(self.checks[-1]))

    def previous(self, step, history, raw, base):
        # The inputs of assembly j+1 are the completed fields of step j.
        # Never relabel the SIMPLE inner residual or the pre-update norm as step j+1.
        if not self.enabled or step<2 or not due(step-1,self.residual):
            return
        row=history[-1]
        if row['it']!=step-1:
            raise RuntimeError('PERF6 history alignment error')
        self.record(row,raw,base,'next_gpu_assembly' if step>=3 else 'bootstrap_assembly')
        if step>=3:
            self.reused.append(step-1)

    def stats(self):
        return dict(scheduled=self.enabled,profile=self.profile,diagnostic_steps=self.calls,
                    field_steps=self.copies,wall_snapshot_steps=self.snapshots,
                    reused_residual_steps=self.reused,checks=self.checks,
                    event_read_seconds=self.read_time,wall_snapshot_seconds=self.snapshot_time,
                    independent_audit_seconds=self.audit_time)
