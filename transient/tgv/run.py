#!/usr/bin/env python3
"""Taylor–Green vortex on a triply periodic P1/P1 mesh."""

import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import backend
from fields import Diagnostics, Series, publish

ROOT = backend.ROOT
CASE = ROOT / "tgv128.case"
TRACE = ("step", "correction", "mom", "cont", "step_rel", "fgmres", "true_rel")


def validate(c):
    expected = set(
        (
            "case N Re order dt steps vtu_every pvd_every print_every monitor monitor_seconds "
            "picard picard_rtol linear_tol restart cap supg pspg graddiv graph verbose solver "
            "omega point_omega patch_omega pre post refresh terminal_nodes interp_width strength audit "
            "sweeps damping pcg"
        ).split()
    )
    if "split" in c:
        expected.add("split")
        if c["split"] not in ("mirror", "shift_x") or (c["split"] == "shift_x" and c.get("N") != 32):
            raise ValueError("Use mirror for any grid or shift_x for the 32³ split check")
    if set(c) != expected:
        raise ValueError(f"Check the case keys {expected^set(c)}")
    if type(c["N"]) != int or c["N"] not in (16, 32, 64, 128) or c["case"] != f"TaylorGreen{c['N']}":
        raise ValueError("Use TaylorGreen16, TaylorGreen32, TaylorGreen64 or TaylorGreen128 with the matching N")
    if c["solver"] not in backend.MODES:
        raise ValueError("Invalid solver")
    for k in "monitor graph verbose audit".split():
        if type(c[k]) != bool:
            raise ValueError(k + " must be true or false")
    for (
        k
    ) in "steps order vtu_every pvd_every print_every picard restart cap pre post terminal_nodes interp_width sweeps pcg refresh".split():
        if type(c[k]) != int or not (int(k != "refresh") <= c[k] < 2**31 - 1):
            raise ValueError("Invalid setting " + k)
    if (
        c["order"] not in (1, 2)
        or c["restart"] > 512
        or c["terminal_nodes"] > 128
        or c["interp_width"] > 8
        or c["terminal_nodes"] < 2
    ):
        raise ValueError("Invalid BDF order or solver size")
    for (
        k
    ) in "Re dt monitor_seconds picard_rtol linear_tol supg pspg graddiv omega point_omega patch_omega strength damping".split():
        v = c[k]
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or v < 0
            or (v == 0 and k not in ("graddiv", "supg"))
        ):
            raise ValueError("Invalid setting " + k)
    if (
        max(c["picard_rtol"], c["linear_tol"]) >= 1
        or max(c[k] for k in ("omega", "point_omega", "patch_omega", "strength", "damping")) > 1
    ):
        raise ValueError("Invalid tolerance or damping")
    if not 1e-9 <= c["dt"] <= 1e5 or not 0.05 <= c["monitor_seconds"] <= 3600:
        raise ValueError("Check dt and monitor_seconds")


def launch_monitor(folder):
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        print("No desktop display. Use monitor.py --png for a snapshot.", flush=True)
        return
    try:
        with (folder / "monitor.log").open("w") as f:
            subprocess.Popen(
                [sys.executable, str(ROOT / "monitor.py"), str(folder)],
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print("Monitor launched separately. To reopen use python monitor.py", flush=True)
    except OSError as e:
        print("Monitor could not start", e, flush=True)


def run(c, cpu, folder, lib, observe=None):
    validate(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = dict(c, graph=c["graph"] and not cpu)
    (folder / f"tgv{c['N']}.case").write_text(json.dumps(c, indent=2) + "\n")
    backend_name = "CPU" if cpu else "CUDA"
    print("Output", folder, flush=True)
    print("Tetrahedral split", c.get("split", "mirror"), flush=True)
    print("ParaView", folder / "tgv.pvd", flush=True)
    last = 0
    series = None
    latest = None
    sum_pic = sum_fg = 0
    max_rel = 0.0
    builds = 0
    start = time.perf_counter()

    def status(label, message=""):
        data = dict(
            status=label,
            backend=backend_name,
            step=last,
            steps=c["steps"],
            pid=os.getpid(),
            message=message,
            vtu_count=0 if series is None else len(series.frames),
            pvd_step=-1 if series is None else series.last_index,
        )
        publish(folder / "status.json", (json.dumps(data, indent=2) + "\n").encode())

    status("Preparing")
    try:
        print(f"Building {c['N']}³ mesh | FGMRES restart {c['restart']} cap {c['cap']} | "
              f"AMG width {c['interp_width']} | {c['solver']} {c['pre']}+{c['post']}", flush=True)
        m, a = backend.cube(c)
        print("Preparing diagnostics and initial VTU", flush=True)
        diag = Diagnostics(a, 1 / c["Re"])
        series = Series(folder, a, c)
        initial, fields = diag.evaluate(a[-1], True)
        series.add(0, fields)
        del fields
        print(
            f"{backend_name} | Re {c['Re']:g} | {c['N']}^3 periodic nodes | {m.ne:,} tets | {4*m.n:,} unknowns | no forcing",
            flush=True,
        )
        print(
            f"BDF{c['order']} | dt {c['dt']:g} | {c['steps']} steps to t={c['steps']*c['dt']:g} | Picard cap {c['picard']} | rtol {c['picard_rtol']:g} | FGMRES {c['linear_tol']:g} | {c['solver']} | graphs {c['graph']}",
            flush=True,
        )
        print(
            f"Initial P1 energy {initial['energy']:.9g} | analytic 0.125 | VTU every {c['vtu_every']} steps | PVD every {c['pvd_every']} new VTUs",
            flush=True,
        )
        (folder / "initial.json").write_text(json.dumps(initial, indent=2) + "\n")
        old_energy = initial["energy"]
        with (folder / "iterations.csv").open("w", newline="", buffering=1) as ft, (
            folder / "history.csv"
        ).open("w", newline="", buffering=1) as fh:
            trace = csv.writer(ft)
            trace.writerow(TRACE)
            history = None

            def iteration(*values):
                trace.writerow(values)

            def accepted(row, state):
                nonlocal history, last, old_energy, sum_pic, sum_fg, max_rel, builds, latest
                step = row["step"]
                save = step % c["vtu_every"] == 0 or step == c["steps"]
                measures, snapshot = diag.evaluate(state, save)
                row.update(measures)
                row.update(
                    energy_ratio=row["energy"] / initial["energy"],
                    decay=(old_energy - row["energy"]) / c["dt"],
                )
                if not np.isfinite(list(row.values())).all():
                    raise ValueError("nonfinite diagnostics")
                if history is None:
                    history = csv.DictWriter(fh, fieldnames=list(row))
                    history.writeheader()
                history.writerow(row)
                last = step
                old_energy = row["energy"]
                sum_pic += row["picard"]
                sum_fg += row["fgmres"]
                max_rel = max(max_rel, row["step_rel"])
                builds = row["coarse_builds"]
                latest = state.copy()
                if save:
                    series.add(step, snapshot)
                    status("Running")
                if step <= 3 or step % c["print_every"] == 0 or step == c["steps"]:
                    print(
                        (
                            "step {step:4d} | t {time:.4f} BDF{order} | Pic {picard:2d} FG {fgmres:3d} | mom {mom:.2e} cont {cont:.2e} rel {step_rel:.2e} | K {energy:.7f} K/K0 {energy_ratio:.5f} | enstrophy {enstrophy:.5f} div {div_rms:.2e} | {seconds:.4f}s"
                        ).format(**row),
                        flush=True,
                    )
                if observe is not None:
                    observe(row, state)

            status("Running")
            if c["monitor"]:
                launch_monitor(folder)
            print("Preparing preconditioner and solver buffers", flush=True)
            backend.integrate(c, cpu, m, a, lib, accepted, iteration)
        if last != c["steps"]:
            raise RuntimeError("integrator stopped before requested time")
        series.flush()
        status("Complete")
    except BaseException as exc:
        try:
            if series is not None and series.frames:
                if latest is not None and last > series.frames[-1][0]:
                    series.add(last, diag.evaluate(latest, True)[1])
                series.flush()
        finally:
            status("Stopped" if isinstance(exc, KeyboardInterrupt) else "Failed", str(exc))
        raise
    print(
        f"Accepted {last} | max step_rel {max_rel:.3e} | Picard {sum_pic} | FGMRES {sum_fg} | coarse builds {builds} | wall {time.perf_counter()-start:.2f}s",
        flush=True,
    )
    print(f"{len(series.frames)} VTUs | {folder/'tgv.pvd'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", nargs="?", type=Path, default=CASE)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--monitor", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--quiet", action="store_true", help="only first three, final and every 50th step"
    )
    p.add_argument("--solver", choices=backend.MODES)
    p.add_argument("--order", type=int, choices=(1, 2))
    for arg in ["steps", "picard", "vtu-every", "pvd-every", "print-every", "refresh"]:
        p.add_argument("--" + arg, type=int)
    for arg in ["dt", "picard-rtol", "linear-tol", "graddiv"]:
        p.add_argument("--" + arg, type=float)
    p.add_argument(
        "--no-compare", action="store_true", help="skip postprocessing after a full case"
    )
    args = p.parse_args()
    c = json.loads(args.case.read_text())
    for k, v in vars(args).items():
        if k in c and k != "case" and v is not None and (k != "verbose" or v):
            c[k] = v
    if args.quiet:
        c["verbose"] = False
        if args.print_every is None:
            c["print_every"] = 50
    if args.no_graph:
        c["graph"] = False
    try:
        validate(c)
    except ValueError as e:
        p.error(str(e))
    lib = backend.compile_code(args.cpu)
    if args.build_only:
        print(lib)
        return
    dest = ROOT / "results" / datetime.datetime.now().strftime(f"tgv{c['N']}_%Y%m%d_%H%M%S_%f")
    run(c, args.cpu, dest, lib)
    if not args.no_compare and c["Re"] == 1600 and math.isclose(c["steps"] * c["dt"], 20):
        try:
            import compare_dns

            compare_dns.compare_auto(prefer=dest, split=c.get("split") == "shift_x")
        except Exception as exc:
            print(
                f"Solver complete. DNS postprocessing failed ({exc}). Reopen with python compare_dns.py"
                + (" --split" if c.get("split") == "shift_x" else ""),
                file=sys.stderr,
            )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Check the last published PVD.", flush=True)
        sys.exit(130)
