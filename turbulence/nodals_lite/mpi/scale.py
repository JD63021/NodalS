#!/usr/bin/env python3
"""Repeat one fixed case across MPI rank counts and compare checkpoints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import datetime
from run import ROOT, np, publish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path, nargs="?", default=ROOT/"mpi/channel.case")
    p.add_argument("--ranks", nargs="+", type=int, default=[1,2,4])
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--channel", nargs=3, type=int)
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
        if args.channel:
            cmd += ["--channel",*map(str,args.channel)]
        subprocess.run(cmd,check=True)
        folder, = out.glob(f"mpi_{n:03d}_*")
        result = json.loads((folder/"result.json").read_text())
        steps = json.loads((folder/"history.json").read_text())
        with np.load(folder/"checkpoint.npz") as cp:
            if reference is None:
                reference = {k:cp[k] for k in ("u","p","k","tau","nut")}
                baseline = result["mean_ms"]
            errors = {k:float(np.linalg.norm(cp[k]-v)/max(np.linalg.norm(v),1.e-30))
                      for k,v in reference.items()}
        row = {key:result[key] for key in ("ranks","mean_ms","median_ms","total_seconds",
               "total_pcg","pressure_misses","scalar_misses","dp","yp","amg_levels","max_rank_rss_kib")}
        row.update(speedup=baseline/result["mean_ms"], relative_L2=errors,
                   amg_build_ms=1000*steps[0]["amg_setup_s"],
                   pressure_median_ms=1000*float(np.median([s["pressure_correction_s"] for s in steps])))
        runs.append(row)
        publish(out/"scaling.json",runs)
    print("Ranks   mean ms   median ms   speedup   AMG build ms   PCG steps   worst field rel L2")
    for r in runs:
        print(f"{r['ranks']:5d} {r['mean_ms']:9.2f} {r['median_ms']:11.2f} "
              f"{r['speedup']:8.2f} {r['amg_build_ms']:14.2f} {r['total_pcg']:11d} "
              f"{max(r['relative_L2'].values()):20.3e}")
    print("Scaling results",out/"scaling.json")


if __name__ == "__main__":
    main()
