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


def launch(case, tmp, ranks, steps, restart=None):
    args = [sys.executable, str(ROOT/"mpi/run.py"), str(case), "--ranks", str(ranks),
            "--steps", str(steps), "--output", str(tmp), "--vtu-every", str(steps)]
    if restart:
        args.extend(["--restart", str(restart)])
    subprocess.run(args,check=True)
    out = sorted(tmp.glob(f"mpi_{ranks:03d}_*"))[-1]
    result = json.loads((out/"result.json").read_text())
    history = json.loads((out/"history.json").read_text())
    with np.load(out/"checkpoint.npz") as cp:
        it = int(cp["it"])
        if it != steps+result["source_iteration"]:
            raise RuntimeError("Checkpoint iteration mismatch")
        for key in FIELDS:
            if not np.isfinite(cp[key]).all():
                raise RuntimeError("Nonfinite solution")
    if result["pressure_misses"] or result["scalar_misses"]:
        raise RuntimeError("True residual missed tolerance")
    if [r["it"] for r in history if r["amg_refresh"]] != list(range(1,steps+1,10)):
        raise RuntimeError("Unexpected AMG refresh schedule")
    grid = ET.parse(out/"vtu"/f"flow_{it:06d}.vtu").find(".//Piece")
    if int(grid.get("NumberOfCells")) != result["tets"]:
        raise RuntimeError("Invalid VTU")
    return out/"checkpoint.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks",type=int,default=4)
    parser.add_argument("--steps",type=int,default=12)
    parser.add_argument("--reference",type=Path,help="M5 checkpoint for the same channel and step count")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        case = ROOT/"mpi/channel.case"
        one = launch(case,out,1,args.steps)
        many = launch(case,out,args.ranks,args.steps)
        print("One vs multiple ranks")
        compare(one,many,1.e-5)
        if args.reference:
            print("M5 vs MPI")
            compare(args.reference,many,1.e-5)
        # Both arms rebuild the hierarchy on restart, with different ownership.
        ref = launch(case,out,1,2,one)
        changed = launch(case,out,args.ranks,2,one)
        print("Repartitioned restart")
        compare(ref,changed,1.e-5)
    print("RANS checks passed")


if __name__ == "__main__":
    main()
