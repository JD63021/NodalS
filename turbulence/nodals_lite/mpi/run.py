#!/usr/bin/env python3
"""Run once from Python. Only the C++ worker is launched through MPI."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from prepare import ROOT, LIB, Case, validate, formulation_settings


def publish(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def output_state(case, folder, tmp, row, base):
    path = tmp / f"state{row['it']}"
    data = np.fromfile(path, np.float64).reshape(len(case.x), 7)
    if not np.isfinite(data).all() or (data[:,4:6]<=0).any() or (data[:,6]<0).any():
        raise RuntimeError("Invalid checkpoint fields")
    fields = np.empty_like(data)
    fields[case.perm] = data
    u = fields[:,:3]
    p, k, tau, nut = fields[:,3:].T
    it = case.source + row["it"]
    if case.sections is not None and "dp" in row:
        case.pipe_metrics(row,u,p)
    if row["checkpoint"]:
        state = dict(X=case.x, E=case.e, u=u, p=p, k=k, tau=tau, nut=nut, it=it,
                     source_iteration=case.source, residual_base=base,
                     physical_settings=json.dumps(case.physical),
                     formulation_settings=json.dumps(formulation_settings(case.cfg)))
        dest = folder / "checkpoint.tmp.npz"
        np.savez(dest, **state)
        dest.replace(folder / "checkpoint.npz")
        if case.cfg.get("archive_checkpoints",False):
            archive = folder / "checkpoints"
            archive.mkdir(exist_ok=True)
            np.savez(archive / "state.tmp.npz", **state)
            (archive / "state.tmp.npz").replace(archive / f"it_{it:06d}.npz")
    if row["vtu"]:
        from vtu_output import write_vtu
        write_vtu(folder/"vtu"/f"flow_{it:06d}.vtu", case.x, case.e, u, p, k,
                  tau, nut, case.we, case.wo, case.wn, True)
    path.unlink()


def run(c):
    validate(c)
    fgs = c["scalar_solver"] == "fgs-fixed"
    ranks = c["ranks"]
    binary = LIB / "nodals_mpi"
    if not binary.is_file():
        raise RuntimeError("Run bash mpi/build.sh first")
    print(f"GS order {c['sweep_order']}, momentum {c['momentum_sweeps']} sweeps, "
          f"interior refresh every {c['momentum_refresh_every']}, "
          f"pressure PCG rtol {c['pressure_rtol']:g} cap {c['pressure_maxiter']}, "
          + (f"fixed k/tau sweeps {c['k_sweeps']}/{c['tau_sweeps']}" if fgs else
             f"k/tau BiCGStab rtol {c['scalar_rtol']:g}"),flush=True)
    start = time.perf_counter()
    case = Case(c)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = Path(c["output"]).expanduser().resolve()/f"mpi_{ranks:03d}_{stamp}"
    out.mkdir(parents=True)
    print("Result directory",out,flush=True)
    publish(out/"launch.case",c)
    history = []
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        case.prepare(tmp)
        prepare_time = time.perf_counter()-start
        publish(out/"partitions.json",case.parts)
        overhead = sum(p["tets"] for p in case.parts)/len(case.e)-1
        print(f"{ranks} MPI ranks, {len(case.x)} nodes, {len(case.e)} tets, "
              f"{100*overhead:.1f}% additional interface cells, setup {prepare_time:.2f} s",flush=True)
        cmd = [os.environ.get("MPIEXEC","mpiexec"),
               *shlex.split(os.environ.get("MPIEXEC_FLAGS","")), "-n",str(ranks),str(binary),str(tmp)]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True,bufsize=1) as proc, \
                (out/"history.jsonl").open("w",buffering=1) as trace:
            try:
                for line in proc.stdout:
                    if line.startswith("SETUP "):
                        setup = float(line.split()[1])
                    elif line.startswith("LEVELS "):
                        levels = list(map(int,line.split()[1:]))
                        print("Distributed AMG",levels,flush=True)
                    elif line.startswith("STEP "):
                        row = json.loads(line[5:])
                        history.append(row)
                        if row["it"] == 1:
                            if "momentum_refresh" not in row:
                                raise RuntimeError("Old MPI executable. Rebuild with bash mpi/build.sh")
                            base = np.array([row["base_mom"],row["base_cont"]])
                        if row["checkpoint"] or row["vtu"]:
                            output_state(case,out,tmp,row,base)
                        trace.write(json.dumps(row,allow_nan=False)+"\n")
                        if "f_pressure" in row:
                            print(f"Moody error, wall {row['wall_friction_error_pct']:+.3f}%, "
                                  f"developed {row['developed_moody_pct']:+.3f}%",flush=True)
                        if "dp" in row:
                            publish(out/"history.json",history)
                            print(f"it={row['it']:4d} mom_abs={row['nonlinear_mom_abs']:.3e} "
                                  f"cont_abs={row['nonlinear_cont_abs']:.3e} dP={row['dp']:.8g} "
                                  f"y+={row['yp']:.3f} flux%={row['outlet_flux_error_pct']:+.3e} "
                                  f"PCG={row['pcg']} rel={row['pressure_true_rtol']:.2e} "
                                  f"k/tau={row['k_iterations']}/{row['tau_iterations']} "
                                  f"rel={row['k_true_rtol']:.2e}/{row['tau_true_rtol']:.2e} "
                                  f"prod_ms={row['production_seconds']*1000:.2f}",flush=True)
                    else:
                        print(line,end="",flush=True)
            except BaseException:
                proc.terminate()
                raise
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode,cmd)
    if not history or not history[-1]["checkpoint"] or not (out/"checkpoint.npz").exists():
        raise RuntimeError("MPI run did not produce a final checkpoint")
    last = history[-1]
    times = np.array([r["production_seconds"] for r in history])
    result = dict(last, backend="cpu_mpi", ranks=ranks, steps=len(history),
                  fixed_iterations=c["fixed_iterations"], nodes=len(case.x), tets=len(case.e),
                  source_iteration=case.source, amg_levels=levels, prepare_seconds=prepare_time,
                  mpi_setup_seconds=setup, total_seconds=time.perf_counter()-start,
                  mean_ms=1000*float(times.mean()), median_ms=1000*float(np.median(times)),
                  total_pcg=sum(r["pcg"] for r in history),
                  pressure_misses=sum(r["pressure_true_rtol"]>c["pressure_rtol"] for r in history),
                  scalar_solver=c["scalar_solver"], sweep_order=c["sweep_order"],
                  scalar_misses=None if fgs else sum(r[s+"_true_rtol"]>c["scalar_rtol"]
                                                      for r in history for s in ("k","tau")),
                  amg_refreshes=sum(r["amg_refresh"] for r in history))
    publish(out/"result.json",result)
    scalar_status="fixed scalar sweeps" if fgs else f"scalar misses {result['scalar_misses']}"
    print(f"Mean {result['mean_ms']:.2f} ms, median {result['median_ms']:.2f} ms, "
          f"pressure misses {result['pressure_misses']}, {scalar_status}",flush=True)
    return out, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path,nargs="?",default=ROOT/"mpi/channel.case")
    p.add_argument("--ranks",type=int)
    p.add_argument("--sweep-order", choices=("local","colored"))
    p.add_argument("--momentum-refresh-every",type=int)
    p.add_argument("--steps",type=int,help="Override the case and run this many fixed iterations")
    p.add_argument("--output")
    p.add_argument("--restart")
    p.add_argument("--vtu-every",type=int)
    p.add_argument("--channel",nargs=3,type=int,metavar=("NX","NY","NZ"))
    a = p.parse_args()
    c = json.loads(a.case.read_text())
    c.setdefault("ranks",4)
    c.setdefault("amg_sweeps",2)
    c.setdefault("amg_rebuild_every",10)
    c.setdefault("amg_l1_omega",1.)
    c.setdefault("checkpoint_every",0)
    c.setdefault("vtu_every",0)
    c.setdefault("report_every",10)
    c.setdefault("flow_relaxation",c["relaxation"])
    c.setdefault("fixed_iterations",False)
    c.setdefault("grading",1.2)
    c.update(backend="cpu_mpi",amg_backend="distributed_sa")
    if a.steps is not None:
        c.update(outer_maxiter=a.steps,fixed_iterations=True)
    if a.channel:
        c.pop("mesh",None)
        c["channel"] = a.channel
    if a.restart:
        c["restart_checkpoint"] = a.restart
    for key in ("ranks","output","vtu_every","sweep_order","momentum_refresh_every"):
        if getattr(a,key) is not None:
            c[key] = getattr(a,key)
    for key in ("mesh","output","restart_checkpoint","potential_initial_file"):
        if c.get(key):
            c[key] = str(Path(c[key]).expanduser().resolve())
    _, result = run(c)
    if not (c["fixed_iterations"] or result["converged"]):
        print("Outer iteration limit reached without convergence.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
