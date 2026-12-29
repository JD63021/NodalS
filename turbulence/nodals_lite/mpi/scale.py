#!/usr/bin/env python3
"""Repeat one fixed case across MPI rank counts and compare checkpoints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import datetime
from run import ROOT, np, publish, memory_table

STAGES = ("assembly_s", "schur_predictor_s", "amg_setup_s", "pressure_correction_s",
          "k_assembly_s", "k_solve_s", "tau_assembly_s", "tau_solve_s", "projection_s")


def means_ms(rows):
    return {key[:-2]:1000*sum(step[key] for step in rows)/len(rows) for key in STAGES}


def first_change(rows, tolerance):
    """Apply only the field-change part of the stopping test to a fixed run."""
    seconds = 0.
    for step in rows:
        seconds += step["production_seconds"]
        change = max(step[key] for key in ("flow_change", "k_change", "tau_change"))
        if step["it"] >= 20 and step.get("momentum_refresh",1) and change < tolerance:
            return step["it"], seconds
    return None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path, nargs="?", default=ROOT/"mpi/channel.case")
    p.add_argument("--ranks", nargs="+", type=int, default=[1,2,4])
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--channel", nargs=3, type=int)
    p.add_argument("--sweep-order", choices=("local","colored"))
    p.add_argument("--momentum-refresh-every", type=int)
    p.add_argument("--memory", action="store_true", help="Compare host, Python and MPI RAM")
    p.add_argument("--output",type=Path,default=Path("results/mpi_scale"))
    args = p.parse_args()
    if min(args.ranks)<1 or len(set(args.ranks))!=len(args.ranks) or args.steps<1:
        p.error("Use positive, distinct rank counts and a positive step count")
    out = args.output.resolve()/datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    runs = []
    reference = None
    for n in args.ranks:
        cmd = [sys.executable,str(ROOT/"mpi/run.py"),str(args.case),"--steps",str(args.steps),
               "--ranks",str(n),"--output",str(out)]
        if args.memory:
            cmd.append("--memory")
        if args.channel:
            cmd += ["--channel",*map(str,args.channel)]
        if args.sweep_order:
            cmd += ["--sweep-order",args.sweep_order]
        if args.momentum_refresh_every is not None:
            cmd += ["--momentum-refresh-every",str(args.momentum_refresh_every)]
        subprocess.run(cmd,check=True)
        folder, = out.glob(f"mpi_{n:03d}_*")
        result = json.loads((folder/"result.json").read_text())
        steps = json.loads((folder/"history.json").read_text())
        case_cfg = json.loads((folder/"launch.case").read_text())
        tolerance = case_cfg["outer_rtol"]
        first, elapsed = first_change(steps,tolerance)
        with np.load(folder/"checkpoint.npz") as cp:
            if reference is None:
                reference = {k:cp[k] for k in ("u","p","k","tau","nut")}
                baseline = result["mean_ms"]
            errors = {k:float(np.linalg.norm(cp[k]-v)/max(np.linalg.norm(v),1.e-30))
                      for k,v in reference.items()}
        row = {key:result[key] for key in ("ranks","mean_ms","median_ms","total_seconds",
               "total_pcg","pressure_misses","scalar_misses","dp","yp","amg_levels","max_rank_rss_kib")}
        reuse = [s for s in steps if not s["amg_refresh"]]
        def mean_stage(name, group):
            return 1000*sum(s[name] for s in group)/len(group) if group else None
        fresh = [s for s in steps if s["momentum_refresh"]]
        lagged = [s for s in steps if not s["momentum_refresh"]]
        row.update(speedup=baseline/result["mean_ms"], relative_L2=errors,
                   assembly_avx2=bool(result.get("assembly_avx2",0)),
                   momentum_refresh_every=case_cfg["momentum_refresh_every"],
                   bulk_ms=mean_stage("bulk_assembly_s",steps),
                   wall_ms=mean_stage("wall_assembly_s",steps),
                   fresh_assembly_ms=mean_stage("assembly_s",fresh),
                   lagged_assembly_ms=mean_stage("assembly_s",lagged),
                   scalar_solver=result["scalar_solver"], sweep_order=result["sweep_order"],
                   outer_rtol=tolerance, first_change_step=first, production_to_change_s=elapsed,
                   reference_ranks=args.ranks[0], phase_mean_ms=means_ms(steps),
                   reuse_mean_ms=means_ms(reuse) if reuse else None,
                   total_k=sum(s["k_iterations"] for s in steps),
                   total_tau=sum(s["tau_iterations"] for s in steps),
                   flux_error_pct=result["outlet_flux_error_pct"],
                   amg_build_ms=1000*steps[0]["amg_setup_s"],
                   pressure_median_ms=1000*float(np.median([s["pressure_correction_s"] for s in steps])))
        if "memory" in result:
            row.update(memory=result["memory"], nodes=result["nodes"], tets=result["tets"])
        runs.append(row)
        publish(out/"scaling.json",runs)
    print(f"GS order {runs[0]['sweep_order']}, scalars {runs[0]['scalar_solver']}. "
          f"Field differences vs {args.ranks[0]} rank(s) at step {args.steps}.")
    if runs[0]["sweep_order"] == "local":
        print("Local GS changes update order with partitioning. Compare convergence as well as fixed-step fields.")
    print("Ranks   mean ms   median ms   speedup   AMG build ms   PCG steps   worst field rel L2")
    for r in runs:
        print(f"{r['ranks']:5d} {r['mean_ms']:9.2f} {r['median_ms']:11.2f} "
              f"{r['speedup']:8.2f} {r['amg_build_ms']:14.2f} {r['total_pcg']:11d} "
              f"{max(r['relative_L2'].values()):20.3e}")
    print("Mean ms per step including setup of AMG. Each phase uses its own rank maximum.")
    print("Ranks   Mom asm   Schur+u       AMG   PCG+corr     k asm   k solve   tau asm tau solve   Project")
    for r in runs:
        print(f"{r['ranks']:5d}" + "".join(f"{r['phase_mean_ms'][k[:-2]]:10.3f}" for k in STAGES))
    print("Momentum assembly (ms). Bulk and wall times exclude wall tau exchange and initial norms.")
    print("Ranks   Bulk mean   BF3 + traction   Full step   Lagged step")
    for r in runs:
        lag = "-" if r["lagged_assembly_ms"] is None else f"{r['lagged_assembly_ms']:.3f}"
        print(f"{r['ranks']:5d} {r['bulk_ms']:11.3f} {r['wall_ms']:16.3f} "
              f"{r['fresh_assembly_ms']:11.3f} {lag:>13}")
    if args.steps >= 20:
        print(f"First full momentum update with all field changes below {runs[0]['outer_rtol']:g}, from step 20. "
              "Production time excludes setup outside the loop, diagnostics and output.")
        for r in runs:
            reached = (f"step {r['first_change_step']}, {r['production_to_change_s']:.3f} s"
                       if r["first_change_step"] is not None else "threshold not reached")
            print(f"{r['ranks']:5d} ranks   {reached}")
    if all("memory" in row for row in runs):
        memory_table(runs)
    print("Scaling results",out/"scaling.json")


if __name__ == "__main__":
    main()
