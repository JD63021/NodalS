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


def linux_kib(path, keys):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return {key: None for key in keys}
    values = {}
    for line in lines:
        name, _, item = line.partition(":")
        if name in keys and item.split() and item.split()[0].isdigit():
            values[name] = int(item.split()[0])
    return {key: values.get(key) for key in keys}


def host_ram():
    return linux_kib("/proc/meminfo", ("MemTotal","MemAvailable","SwapTotal","SwapFree"))


def mib(kib):
    return "-" if kib is None else f"{kib/1024:.1f}"


def memory_table(rows):
    print("RAM in MiB across MPI workers. Added = last step minus MPI context.")
    print("Ranks  Basis    Context      Setup     Step 1       Last      Added  Peak sum  Max rank  Prep peak")
    for row in rows:
        info = row["memory"]
        worker = info["workers"]
        keys = ("mpi_init","setup","first_step","last_step")
        basis = info["basis"]
        values = [worker[key][basis] for key in keys]
        values += [info["added_kib"],worker["after_output"]["sum_peak_rss_kib"],
                   worker["after_output"]["max_peak_rss_kib"],info["prep_peak_rss_kib"]]
        print(f"{row['ranks']:5d}  {basis[:3].upper():>5}" + "".join(f"{mib(x):>11}" for x in values))
    print("Peak sum adds individual RSS peaks, which can occur at different times and include shared pages.")
    print("Prep peak is the separate Python launcher's peak RSS through mesh preparation.")


ORIGINAL_MODES = ("baseline", "overlap", "compact")
PRESSURE_MODES = ORIGINAL_MODES + ("schur", "mixed")


def core_options(parser):
    parser.add_argument("--packed-indices",choices=("int32","auto"),
                        help="Use 16-bit local columns where possible with auto")
    parser.add_argument("--pcg-reductions",choices=("standard","batched"),
                        help="Combine Krylov scalar reductions")
    parser.add_argument("--partition",choices=("weighted","planes"),
                        help="Use coordinate cuts weighted by cell work or favor whole planes")


def pressure_details(history, sizes):
    # The worker reduces accumulated local times once, outside the measured
    # stages. Report arithmetic means across ranks and outer iterations.
    def mean_ms(key):
        return 1000.*sum(row[key] for row in history)/len(history)
    fields = ("pcg", "correction", "cycle", "spmv", "check", "post", "wait",
              "dots", "coarse_mpi", "corr_mpi")
    times = {k: mean_ms("pr_"+k+"_s") for k in fields}
    count = sum(row["pcg"] for row in history)
    factor = len(history)/count if count else 0.
    levels = []
    for i, n in enumerate(sizes):
        key = f"pr_l{i}"
        levels.append(dict(rows=n, nnz=int(history[0][key+"_nnz"]),
                           stored=int(history[0][key+"_stored"]),
                           p_nnz=int(history[0][key+"_p_nnz"]),
                           index16=int(history[0][key+"_index16"]),
                           ghosts=int(history[0][key+"_ghosts"]),
                           mean_ms=mean_ms(key+"_s"), wait_ms=mean_ms(key+"_wait_s")))
    print("Pressure breakdown in ms per outer iteration, averaged over ranks")
    print("   PCG    Correct   V-cycle   Schur mv   True check   Post    Wait    Dots  Coarse MPI  Corr MPI")
    print(" ".join(f"{times[k]:{w}.3f}" for k,w in zip(fields,(7,9,9,10,12,6,7,7,11,9))))
    print("MPI times are included in the operations above. Wait measures exposed halo wait.")
    complexity = sum(level["nnz"] for level in levels)/levels[0]["nnz"]
    print(f"AMG operator complexity {complexity:.3f} (total A entries / fine A entries)")
    print("Level     Rows       A nnz      Stored       P nnz      Ghosts   ms/cycle   wait/cycle")
    for i, level in enumerate(levels):
        print(f"{i:5d} {level['rows']:8d} {level['nnz']:11d} {level['stored']:11d} "
              f"{level['p_nnz']:11d} {level['ghosts']:11d} {level['mean_ms']*factor:10.4f} {level['wait_ms']*factor:12.4f}")
    batches = sum(row["pr_dot_batches"] for row in history)
    shorts = sum(l["index16"] for l in levels)
    print(f"PCG scalar MPI reductions {batches}, 16-bit local column indices {shorts}")
    return dict(rank_mean_ms=times, levels=levels, operator_complexity=complexity,
                dot_batches=batches, index16=shorts,
                ms_per_cycle=times["cycle"]*factor if count else None)


def run(c):
    validate(c)
    mode = c.setdefault("pressure_mode", "baseline")
    profile = c.setdefault("pressure_profile", False)
    if mode not in PRESSURE_MODES or type(profile) is not bool:
        raise ValueError("Invalid pressure_mode or pressure_profile")
    interp = c.setdefault("amg_interp_max", 4)
    if type(interp) is not int or interp not in range(1,5):
        raise ValueError("amg_interp_max must be an integer between 1 and 4")
    indices = c.setdefault("packed_indices", "int32")
    reductions = c.setdefault("pcg_reductions", "standard")
    if indices not in ("int32", "auto") or reductions not in ("standard", "batched"):
        raise ValueError("Invalid packed_indices or pcg_reductions")
    if indices=="auto" and mode not in ("compact","schur","mixed"):
        raise ValueError("Auto indices require compact, schur or mixed pressure mode")
    print(f"Pressure mode {mode}, interpolation cap {interp}, profiling {profile}, "
          f"indices {indices}, reductions {reductions}, partition {c['partition']}", flush=True)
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
    memory = None
    if c.get("measure_memory", False):
        before = host_ram()
        memory = dict(host_before_kib=before, workers={})
        print(f"Host before mesh (MiB)  total {mib(before['MemTotal'])}  "
              f"available {mib(before['MemAvailable'])}  free swap {mib(before['SwapFree'])}", flush=True)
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
        cmd.extend(["--pressure-mode",mode,"--amg-interp-max",str(interp)])
        if indices == "auto":
            cmd.append("--auto-indices")
        if reductions == "batched":
            cmd.append("--batch-dots")
        if profile:
            cmd.append("--pressure-profile")
        if memory is not None:
            cmd.append("--memory")
            launcher = linux_kib("/proc/self/status", ("VmRSS","VmHWM"))
            memory.update(prep_peak_rss_kib=launcher["VmHWM"],launcher_ready_rss_kib=launcher["VmRSS"],
                          host_ready_kib=host_ram())
            print(f"Python after preparation (MiB)  resident {mib(launcher['VmRSS'])}  "
                  f"peak {mib(launcher['VmHWM'])}", flush=True)
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True,bufsize=1) as proc, \
                (out/"history.jsonl").open("w",buffering=1) as trace:
            try:
                for line in proc.stdout:
                    if memory is not None and line.startswith("MEMORY "):
                        _, phase, *data = line.split()
                        rss, pss, peak_sum, peak_max = (int(x) if int(x)>=0 else None for x in data)
                        memory["workers"][phase] = dict(rss_kib=rss, pss_kib=pss,
                            sum_peak_rss_kib=peak_sum, max_peak_rss_kib=peak_max)
                    elif line.startswith("SETUP "):
                        setup = float(line.split()[1])
                    elif line.startswith("LEVELS "):
                        levels = list(map(int,line.split()[1:]))
                        print("Distributed AMG",levels,flush=True)
                    elif line.startswith("STEP "):
                        row = json.loads(line[5:])
                        history.append(row)
                        if row["it"] == 1:
                            if (row.get("amg_interp_max") != interp or
                                    row.get("auto_indices") != (indices=="auto") or
                                    row.get("batch_dots") != (reductions=="batched") or
                                    (profile and "pr_l0_index16" not in row)):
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
                  partition=c["partition"], extra_tets_pct=100*overhead,
                  packed_indices=indices, pcg_reductions=reductions,
                  pressure_target=c["pressure_rtol"],
                  pressure_worst_rtol=max(r["pressure_true_rtol"] for r in history),
                  pressure_misses=sum(r["pressure_true_rtol"]>c["pressure_rtol"] for r in history),
                  scalar_solver=c["scalar_solver"], sweep_order=c["sweep_order"],
                  scalar_misses=None if fgs else sum(r[s+"_true_rtol"]>c["scalar_rtol"]
                                                      for r in history for s in ("k","tau")),
                  amg_refreshes=sum(r["amg_refresh"] for r in history))
    if memory is not None:
        workers = memory["workers"]
        if set(workers) != {"mpi_init","setup","first_step","last_step","after_output"}:
            raise RuntimeError("Missing MPI memory samples. Rebuild with bash mpi/build.sh")
        basis = "pss_kib" if all(s["pss_kib"] is not None for s in workers.values()) else "rss_kib"
        start_ram, end_ram = workers["mpi_init"][basis], workers["last_step"][basis]
        added = None if start_ram is None or end_ram is None else end_ram-start_ram
        memory.update(basis=basis, added_kib=added, host_after_kib=host_ram())
        result["memory"] = memory
        memory_table([result])
    result.update(pressure_mode=mode, pcg_mean_ms=1000.*sum(r["pcg_s"] for r in history)/len(history),
                  correction_mean_ms=1000.*sum(r["correction_s"] for r in history)/len(history))
    if profile:
        result["pressure_profile"] = pressure_details(history, levels)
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
    p.add_argument("--memory",action="store_true",help="Report host, Python and MPI memory in MiB")
    p.add_argument("--pressure-mode",choices=PRESSURE_MODES)
    core_options(p)
    p.add_argument("--amg-interp-max",type=int,choices=range(1,5),
                   help="Maximum entries per prolongation row including the home aggregate")
    p.add_argument("--pressure-profile",action="store_true",help="Measure PCG, MPI and each AMG level")
    p.add_argument("--steps",type=int,help="Override the case and run this many fixed iterations")
    p.add_argument("--output")
    p.add_argument("--restart")
    p.add_argument("--vtu-every",type=int)
    p.add_argument("--channel",nargs=3,type=int,metavar=("NX","NY","NZ"))
    a = p.parse_args()
    c = json.loads(a.case.read_text())
    if a.memory:
        c["measure_memory"] = True
    if a.pressure_mode:
        c["pressure_mode"] = a.pressure_mode
    if a.amg_interp_max is not None:
        c["amg_interp_max"] = a.amg_interp_max
    if a.pressure_profile:
        c["pressure_profile"] = True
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
    for key in ("ranks","output","vtu_every","sweep_order","momentum_refresh_every",
                "packed_indices","pcg_reductions","partition"):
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
