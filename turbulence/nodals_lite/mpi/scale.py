#!/usr/bin/env python3
"""Repeat one fixed case across MPI rank counts and compare checkpoints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import datetime
from run import ROOT, np, publish, memory_table, core_options, PRESSURE_MODES, ORIGINAL_MODES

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


def pressure_comparison(runs):
    print("Same-rank pressure comparison, mean ms per outer step including AMG setup")
    print("Ranks Mode         Total  PCG+corr      PCG  Correct    AMG-up   Speed   PCG it  Miss  Max rel L2  Worker MiB")
    for r in runs:
        stage = r["phase_mean_ms"]
        ram = "-"
        if "memory" in r:
            info = r["memory"]
            last = info["workers"]["last_step"][info["basis"]]
            if last is not None:
                ram = f"{last/1024:.1f}"
        print(f"{r['ranks']:5d} {r['variant']:9} {r['mean_ms']:8.2f} "
              f"{stage['pressure_correction']:9.2f} {stage['pcg']:8.2f} {stage['correction']:8.2f} "
              f"{stage['amg_setup']:9.2f} {r['speedup']:7.2f} {r['total_pcg']:8d} "
              f"{r['pressure_misses']:5d} {max(r['relative_L2'].values()):11.3e} {ram:11}")
    print(f"Speed and field differences use {runs[0]['variant']} at the same rank count. "
          "Each phase uses its own rank maximum.")
    print("Rank means inside PCG, ms per outer step. Communication columns overlap operation times.")
    print("Ranks Mode       V-cycle   Schur mv    Check     Post     Wait     Dots  Coarse MPI  Corr MPI  ms/cycle")
    for r in runs:
        details = r["pressure_profile"]
        t = details["rank_mean_ms"]
        cycle = details["ms_per_cycle"]
        cost = "-" if cycle is None else f"{cycle:.3f}"
        print(f"{r['ranks']:5d} {r['variant']:9} {t['cycle']:8.2f} {t['spmv']:10.2f} "
              f"{t['check']:8.2f} {t['post']:8.2f} {t['wait']:8.2f} {t['dots']:8.2f} "
              f"{t['coarse_mpi']:11.2f} {t['corr_mpi']:9.2f} {cost:9}")
    print(f"PCG+corr and total speedups vs {runs[0]['ranks']} rank(s) in the same mode. "
          f"Maximum true pressure residual target {runs[0]['pressure_target']:g}.")
    print("Ranks Mode      PCG+corr x  Total x   L1 A nnz  Complexity   Max rel     Final dP   Flux err %")
    for r in runs:
        details = r["pressure_profile"]
        levels = details["levels"]
        nnz = levels[1]["nnz"] if len(levels)>1 else 0
        print(f"{r['ranks']:5d} {r['variant']:9} {r['pressure_rank_speedup']:10.2f} "
              f"{r['total_rank_speedup']:8.2f} {nnz:10d} {details['operator_complexity']:11.3f} "
              f"{r['pressure_worst_rtol']:9.3e} {r['dp']:12.7g} {r['flux_error_pct']:12.3e}")


# Each row changes one additional feature of the same mixed P4 case.
CORE_VARIANTS = {
    "mixed":   ("int32", "standard", "weighted"),
    "index16": ("auto",  "standard", "weighted"),
    "batched": ("auto",  "batched",  "weighted"),
    "planes":  ("auto",  "batched",  "planes"),
}


def core_comparison(runs):
    first = runs[0]["ranks"]
    print(f"Core scaling, ms per outer step. Speedups vs {first} rank(s) of each variant. "
          "Reuse excludes full AMG updates.")
    print("Ranks Variant      Total    Reuse  MIUPS  Total x  PCG+corr   PCG x  vs 4 x  PCG it  Miss  Max field L2  Worker MiB")
    for r in runs:
        phase = r["phase_mean_ms"]
        reuse = "-" if r["reuse_ms"] is None else f"{r['reuse_ms']:.2f}"
        x4 = r.get("pressure_vs_four")
        vs4 = "-" if x4 is None else f"{x4:.2f}"
        ram = "-"
        if "memory" in r:
            mem = r["memory"]
            last = mem["workers"]["last_step"][mem["basis"]]
            if last is not None:
                ram = f"{last/1024:.1f}"
        print(f"{r['ranks']:5d} {r['variant']:8} {r['mean_ms']:9.2f} {reuse:>8} "
              f"{r['miups']:6.2f} {r['total_rank_speedup']:8.2f} {phase['pressure_correction']:9.2f} "
              f"{r['pressure_rank_speedup']:7.2f} {vs4:>7} {r['total_pcg']:7d} {r['pressure_misses']:5d} "
              f"{max(r['relative_L2'].values()):13.3e} {ram:>11}")
    print("Both PCG speedups include correction. Fields use mixed at the same rank count.")
    print("Plane cuts can change local GS ordering. Compare convergence and total PCG steps.")
    print("Rank means in ms. Wait and Dots are nested times. Calls count PCG scalar reductions over the run.")
    print("Ranks Variant    V-cycles  Schur ms     Wait     Dots  Calls   16b M   Ghost L0  Ghost L1  Extra %   Max rel     Final dP  Flux err %")
    for r in runs:
        details = r["pressure_profile"]
        levels = details["levels"]
        t = details["rank_mean_ms"]
        ghosts = levels[1]["ghosts"] if len(levels)>1 else 0
        print(f"{r['ranks']:5d} {r['variant']:8} {t['cycle']:9.2f} {t['spmv']:9.2f} "
              f"{t['wait']:8.2f} {t['dots']:8.2f} {details['dot_batches']:6d} "
              f"{details['index16']/1e6:7.2f} {levels[0]['ghosts']:10d} {ghosts:9d} "
              f"{r['extra_tets_pct']:8.2f} {r['pressure_worst_rtol']:9.3e} "
              f"{r['dp']:12.7g} {r['flux_error_pct']:11.3e}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path, nargs="?", default=ROOT/"mpi/channel.case")
    p.add_argument("--ranks", nargs="+", type=int)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--channel", nargs=3, type=int)
    p.add_argument("--sweep-order", choices=("local","colored"))
    p.add_argument("--momentum-refresh-every", type=int)
    p.add_argument("--memory", action="store_true", help="Compare host, Python and MPI RAM")
    core_options(p)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--compare-cores", action="store_true",
                           help="Compare mixed P4, local index compression, batched PCG and plane cuts")
    selection.add_argument("--pressure-mode", choices=PRESSURE_MODES)
    selection.add_argument("--compare-pressure", action="store_true",
                           help="Profile baseline, overlap and compact at each rank count")
    selection.add_argument("--compare-mixed", action="store_true",
                           help="Profile compact, schur, mixed and mixed with narrower interpolation")
    p.add_argument("--amg-interp-max", type=int, choices=range(1,5),
                   help="Interpolation cap. With --compare-mixed, cap of the last variant only (default 3)")
    p.add_argument("--pressure-profile", action="store_true", help="Time PCG, MPI and AMG levels")
    p.add_argument("--output",type=Path,default=Path("results/mpi_scale"))
    args = p.parse_args()
    if args.ranks is None:
        args.ranks = [1,2,4,8,16] if args.compare_cores else [1,2,4]
    if min(args.ranks)<1 or len(set(args.ranks))!=len(args.ranks) or args.steps<1:
        p.error("Use positive, distinct rank counts and a positive step count")
    comparing = args.compare_pressure or args.compare_mixed or args.compare_cores
    tuning = (args.packed_indices, args.pcg_reductions, args.partition)
    if args.compare_cores:
        if any(tuning) or args.amg_interp_max not in (None,4):
            p.error("--compare-cores sets the partition, index format, reductions and interpolation cap")
        variants = [(label,"mixed",4) for label in CORE_VARIANTS]
    elif args.compare_mixed:
        cap = args.amg_interp_max or 3
        if cap == 4:
            p.error("Use 1, 2 or 3 for the reduced interpolation cap")
        variants = [("compact","compact",4), ("schur","schur",4), ("mixed","mixed",4),
                    (f"mixed-p{cap}","mixed",cap)]
    else:
        modes = ORIGINAL_MODES if args.compare_pressure else (args.pressure_mode,)
        variants = [(mode,mode,args.amg_interp_max) for mode in modes]
    out = args.output.resolve()/datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    runs = []
    reference = None
    rank_reference = {}
    for n, (label, mode, cap) in ((n, v) for n in args.ranks for v in variants):
        if comparing and label == variants[0][0]:
            reference = None
        target = out/label if comparing else out
        cmd = [sys.executable,str(ROOT/"mpi/run.py"),str(args.case),"--steps",str(args.steps),
               "--ranks",str(n),"--output",str(target)]
        if mode is not None:
            cmd += ["--pressure-mode",mode]
        if cap is not None:
            cmd += ["--amg-interp-max",str(cap)]
        options = CORE_VARIANTS[label] if args.compare_cores else tuning
        for opt, value in zip(("--packed-indices","--pcg-reductions","--partition"),options):
            if value is not None:
                cmd += [opt,value]
        if args.pressure_profile or comparing:
            cmd.append("--pressure-profile")
        if args.memory:
            cmd.append("--memory")
        if args.channel:
            cmd += ["--channel",*map(str,args.channel)]
        if args.sweep_order:
            cmd += ["--sweep-order",args.sweep_order]
        if args.momentum_refresh_every is not None:
            cmd += ["--momentum-refresh-every",str(args.momentum_refresh_every)]
        subprocess.run(cmd,check=True)
        folder, = target.glob(f"mpi_{n:03d}_*")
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
        row = {key:result[key] for key in ("ranks","steps","mean_ms","median_ms","total_seconds",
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
                   reference_ranks=n if comparing else args.ranks[0],
                   variant=label or result["pressure_mode"],
                   partition=result["partition"], extra_tets_pct=result["extra_tets_pct"],
                   pcg_reductions=result["pcg_reductions"], packed_indices=result["packed_indices"],
                   nodes=result["nodes"], tets=result["tets"],
                   miups=result["tets"]/(1000*result["mean_ms"]),
                   reuse_ms=mean_stage("production_seconds",reuse),
                   reference_variant=variants[0][0] or result["pressure_mode"],
                   amg_interp_max=result["amg_interp_max"], amg_fp32=result["amg_fp32"],
                   schur_packed=result["schur_packed"], pressure_target=result["pressure_target"],
                   pressure_worst_rtol=result["pressure_worst_rtol"],
                   pressure_mode=result["pressure_mode"], phase_mean_ms=means_ms(steps),
                   reuse_mean_ms=means_ms(reuse) if reuse else None,
                   total_k=sum(s["k_iterations"] for s in steps),
                   total_tau=sum(s["tau_iterations"] for s in steps),
                   flux_error_pct=result["outlet_flux_error_pct"],
                   amg_build_ms=1000*steps[0]["amg_setup_s"],
                   pressure_median_ms=1000*float(np.median([s["pressure_correction_s"] for s in steps])))
        row["phase_mean_ms"].update(pcg=result["pcg_mean_ms"],correction=result["correction_mean_ms"])
        pressure_ms = row["phase_mean_ms"]["pressure_correction"]
        p0, t0 = rank_reference.setdefault(row["variant"], (pressure_ms,row["mean_ms"]))
        row.update(rank_speedup_reference=args.ranks[0], pressure_rank_speedup=p0/pressure_ms,
                   total_rank_speedup=t0/row["mean_ms"])
        if "pressure_profile" in result:
            row["pressure_profile"] = result["pressure_profile"]
        if "memory" in result:
            row["memory"] = result["memory"]
        runs.append(row)
        publish(out/"scaling.json",runs)
    if args.compare_cores:
        four = {r["variant"]:r["phase_mean_ms"]["pressure_correction"] for r in runs if r["ranks"]==4}
        for row in runs:
            if row["variant"] in four:
                row["pressure_vs_four"] = four[row["variant"]]/row["phase_mean_ms"]["pressure_correction"]
        publish(out/"scaling.json",runs)
        core_comparison(runs)
        print("Core comparison",out/"scaling.json")
        return
    if comparing:
        pressure_comparison(runs)
        print("Pressure comparison",out/"scaling.json")
        return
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
    print("Pressure split (ms). Separate rank maxima.")
    print("Ranks   Pressure mode       PCG   Correction")
    for r in runs:
        print(f"{r['ranks']:5d} {r['pressure_mode']:>15} {r['phase_mean_ms']['pcg']:9.3f} "
              f"{r['phase_mean_ms']['correction']:12.3f}")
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
