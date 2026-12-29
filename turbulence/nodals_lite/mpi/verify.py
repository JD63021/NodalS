#!/usr/bin/env python3
"""Integration test for the MPI runner and optional M5 checkpoint comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from run import ROOT, np

FIELDS = ("u", "p", "k", "tau", "nut")


def compare(a, b, limit):
    with np.load(a) as ref, np.load(b) as other:
        for k in ("X", "E", "it"):
            np.testing.assert_array_equal(ref[k],other[k])
        for k in FIELDS:
            x,y = ref[k],other[k]
            error = np.linalg.norm(y-x)/max(np.linalg.norm(x),1.e-30)
            print(f"{k} relative L2 {error:.5e}")
            if not error < limit:
                raise RuntimeError(f"{k} rank or baseline discrepancy")


def launch(case, tmp, ranks, steps, restart=None, pressure_mode=None, interp_max=4):
    args = [sys.executable, str(ROOT/"mpi/run.py"), str(case), "--ranks", str(ranks),
            "--steps", str(steps), "--output", str(tmp), "--vtu-every", str(steps)]
    if pressure_mode:
        args.extend(["--pressure-mode",pressure_mode,"--pressure-profile",
                     "--amg-interp-max",str(interp_max)])
    if restart:
        args.extend(["--restart", str(restart)])
    subprocess.run(args,check=True)
    out = sorted(tmp.glob(f"mpi_{ranks:03d}_*"))[-1]
    result = json.loads((out/"result.json").read_text())
    history = json.loads((out/"history.json").read_text())
    cfg = json.loads((out/"launch.case").read_text())
    with np.load(out/"checkpoint.npz") as cp:
        it = int(cp["it"])
        if it != steps+result["source_iteration"]:
            raise RuntimeError("Checkpoint iteration mismatch")
        for key in FIELDS:
            if not np.isfinite(cp[key]).all():
                raise RuntimeError("Nonfinite solution")
    if pressure_mode:
        if result["pressure_mode"] != pressure_mode:
            raise RuntimeError("Wrong pressure mode")
        levels = result["pressure_profile"]["levels"]
        if [l["rows"] for l in levels] != result["amg_levels"]:
            raise RuntimeError("Incomplete pressure level profile")
        if result["amg_interp_max"] != interp_max:
            raise RuntimeError("Wrong interpolation cap")
        if result["amg_fp32"] != (pressure_mode == "mixed" and len(levels)>1):
            raise RuntimeError("Wrong V-cycle precision")
        if result["schur_packed"] != (pressure_mode in ("schur","mixed") and len(levels)>1):
            raise RuntimeError("Wrong Schur operator")
        for level in levels[:-1]:
            if not level["rows"] <= level["p_nnz"] <= interp_max*level["rows"]:
                raise RuntimeError("Invalid prolongation count")
        for level in levels:
            if not 0 < level["stored"] <= level["nnz"]:
                raise RuntimeError("Invalid pressure operator storage count")
    if result["pressure_misses"] or result["scalar_misses"]:
        raise RuntimeError("True residual missed tolerance")
    if [r["it"] for r in history if r["amg_refresh"]] != list(range(1,steps+1,cfg["amg_rebuild_every"])):
        raise RuntimeError("Unexpected AMG refresh schedule")
    updates = [r["it"] for r in history if r["momentum_refresh"]]
    if updates != list(range(1,steps+1,cfg["momentum_refresh_every"])):
        raise RuntimeError("Unexpected momentum refresh schedule")
    if cfg["scalar_solver"] == "fgs-fixed":
        if result["scalar_misses"] is not None:
            raise RuntimeError("FGS should not report Krylov tolerance misses")
        for row in history:
            if row["amg_fine_only"] != (cfg["amg_refresh_fine"] and not row["amg_refresh"]):
                raise RuntimeError("Unexpected fine refresh")
            for field in ("k", "tau"):
                if row[field+"_iterations"] != cfg[field+"_sweeps"]:
                    raise RuntimeError("Incorrect scalar sweep count")
                if not np.isfinite(row[field+"_true_rtol"]):
                    raise RuntimeError("Invalid scalar residual")
            if row["momentum_sweeps"] != cfg["momentum_sweeps"] or row["pcg"] > cfg["pressure_maxiter"]:
                raise RuntimeError("Incorrect flow iteration counts")
    grid = ET.parse(out/"vtu"/f"flow_{it:06d}.vtu").find(".//Piece")
    if int(grid.get("NumberOfCells")) != result["tets"]:
        raise RuntimeError("Invalid VTU")
    return out/"checkpoint.npz"


def check_cores(out,ranks):
    # Colored sweeps isolate the linear solver from changes in local GS
    # ordering. Force fine-only and full refreshes in three outer steps.
    cfg = json.loads((ROOT/"mpi/channel_fgs.case").read_text())
    cfg.update(sweep_order="colored", pressure_rtol=1.e-8, pressure_maxiter=300,
               amg_rebuild_every=2, momentum_refresh_every=2)
    case = out/"cores.case"
    case.write_text(json.dumps(cfg))
    subprocess.run([sys.executable,str(ROOT/"mpi/scale.py"),str(case),"--compare-cores",
                    "--ranks",str(ranks),"--steps","3","--output",str(out)],check=True)
    summary, = out.glob("*/scaling.json")
    runs = json.loads(summary.read_text())
    if [r["variant"] for r in runs] != ["mixed","index16","batched","planes"]:
        raise RuntimeError("Core comparison incomplete")
    for r in runs:
        if r["pressure_misses"] or max(r["relative_L2"].values()) >= 1.e-5:
            raise RuntimeError(f"Core comparison failed for {r['variant']}")
        if r["variant"] != "mixed" and not r["pressure_profile"]["index16"]:
            raise RuntimeError("Expected 16-bit local indices on the small grid")
        if (r["partition"]=="planes") != (r["variant"]=="planes"):
            raise RuntimeError("Wrong partition option")
        if ranks>1 and r["variant"] in ("batched","planes"):
            if r["pressure_profile"]["dot_batches"] >= 3*r["total_pcg"]+2*r["steps"]:
                raise RuntimeError("Expected fewer scalar reductions")
    print("Core comparison checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks",type=int,default=4)
    parser.add_argument("--steps",type=int,default=12)
    parser.add_argument("--fgs",action="store_true",help="Check both sweep orders on the 115200-tet channel")
    parser.add_argument("--reference",type=Path,help="M5 checkpoint for the same channel and step count")
    parser.add_argument("--pressure",action="store_true",help="Compare pressure modes at fixed ownership")
    parser.add_argument("--cores",action="store_true",help="Only check the mixed core scaling options")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        if args.cores:
            check_cores(out,args.ranks)
            return
        case = ROOT/"mpi/channel.case"
        rank_limit = 1.e-5
        if args.fgs:
            cfg = json.loads((ROOT/"mpi/channel_fgs.case").read_text())
            # Partition-dependent AMG can change PCG counts with the looser
            # pressure solve. Use the case's outer tolerance as a regression
            # bound on each colored field. The strict test stays at 1e-5.
            rank_limit = cfg["outer_rtol"]
            case = out/"colored.case"
            case.write_text(json.dumps(dict(cfg, sweep_order="colored")))
        one = launch(case,out,1,args.steps)
        many = launch(case,out,args.ranks,args.steps)
        print("One vs multiple ranks")
        compare(one,many,rank_limit)
        if args.pressure:
            for mode in ("overlap","compact","schur","mixed"):
                other = launch(case,out,args.ranks,args.steps,pressure_mode=mode)
                print(f"Baseline vs {mode} on {args.ranks} ranks")
                compare(many,other,1.e-5)
            # Narrow interpolation can change iteration counts on loose solves.
            # Check the true residuals and compare fields at a tight tolerance.
            tight = out/"transfer.case"
            tight_cfg = json.loads(case.read_text())
            tight_cfg.update(pressure_rtol=1.e-8, pressure_maxiter=300)
            tight.write_text(json.dumps(tight_cfg))
            count = min(3,args.steps)
            full = launch(tight,out,args.ranks,count,pressure_mode="compact")
            narrow = launch(tight,out,args.ranks,count,pressure_mode="mixed",interp_max=3)
            print("FP64 compact vs mixed with interpolation cap 3 at tight pressure tolerance")
            compare(full,narrow,1.e-5)
        if args.reference:
            print("M5 vs MPI")
            compare(args.reference,many,1.e-5)
        # Both arms rebuild the hierarchy on restart, with different ownership.
        ref = launch(case,out,1,2,one)
        changed = launch(case,out,args.ranks,2,one)
        print("Repartitioned restart")
        compare(ref,changed,rank_limit)
        if args.fgs:
            # Local sweeps depend on partition boundaries. Check repeatability
            # at fixed ownership and independent pass counts instead.
            case = out/"local.case"
            # Full diagnostic assemblies on lagged steps must leave the
            # production cache intact. Use independent AMG and flow intervals.
            local = dict(cfg, sweep_order="local", k_sweeps=1, tau_sweeps=3,
                         amg_rebuild_every=2, momentum_refresh_every=3)
            case.write_text(json.dumps(dict(local, report_every=1)))
            a = launch(case,out,args.ranks,4,one)
            case.write_text(json.dumps(dict(local, report_every=4)))
            b = launch(case,out,args.ranks,4,one)
            print("Local sweep repeatability with different diagnostic intervals")
            compare(a,b,1.e-12)
    print("RANS checks passed")


if __name__ == "__main__":
    main()
