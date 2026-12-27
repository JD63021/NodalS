#!/usr/bin/env python3
"""Plot M4 through M4.3 histories against the Incompact3d TGV reference."""

import argparse
import csv
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "reference" / "dns_re1600.csv"
OUT = ROOT / "comparison"
STYLES = {512: ("#192f48", "-"), 16: ("#c65020", "-"), 32: ("#007e80", "-"),
          64: ("#7847ae", "-"), 128: ("#1464c0", "-"), "32x": ("#b24e83", "--")}
TRACK = ("energy", "fraction", "decay", "enstrophy")
MATCH = ("Re", "dt", "steps", "order", "supg", "pspg", "graddiv", "picard_rtol", "linear_tol")


def reference():
    data = np.genfromtxt(SOURCE, delimiter=",", names=True)
    r = {k: data[k] for k in data.dtype.names}
    r["fraction"] = r["energy"] / r["energy"][0]
    if (
        len(data) != 1001
        or not np.allclose(r["time"], np.arange(1001) * 0.02)
        or not np.isclose(r["energy"][0], 0.125)
        or not np.isclose(r["energy"][-1], 0.0215364180706)
        or not np.isclose(r["enstrophy"][0], 0.375)
    ):
        raise ValueError("Unexpected DNS reference. Re-extract the reference directory.")
    r.update(n=512, label="512³ DNS", backend="DNS", path=str(SOURCE))
    return r


def metadata(folder):
    case = next(folder.glob("tgv*.case"), None)
    if case is None:
        raise ValueError(f"{folder} needs a saved TGV case")
    cfg = json.loads(case.read_text())
    status = json.loads((folder / "status.json").read_text())
    if (
        cfg["N"] not in (16, 32, 64, 128)
        or cfg["Re"] != 1600
        or not math.isclose(cfg["dt"] * cfg["steps"], 20)
        or status["status"] != "Complete"
        or status["step"] != cfg["steps"]
    ):
        raise ValueError(f"Expected a completed Re = 1600 run ending at t = 20 in {folder}")
    return cfg, status


def series_key(cfg):
    return "32x" if cfg.get("split", "mirror") == "shift_x" else cfg["N"]


def discover(prefer=None, split=False):
    # Only use full runs. A later smoke test must not hide a completed trajectory.
    choices = {}
    for root in [ROOT / "results", ROOT.parent / "NodalS_TGV_M4_2" / "results",
                 ROOT.parent / "NodalS_TGV_M4_1" / "results",
                 ROOT.parent / "NodalS_TGV_M4" / "results"]:
        for folder in root.glob("tgv*_*"):
            try:
                cfg, _ = metadata(folder)
                stamp = (folder / "history.csv").stat().st_mtime_ns
            except (OSError, KeyError, ValueError):
                continue
            n = series_key(cfg)
            if n not in choices or stamp > choices[n][0]:
                choices[n] = (stamp, folder)
    if prefer is not None:
        cfg, _ = metadata(prefer)
        choices[series_key(cfg)] = (0, prefer)
    if split:
        if 32 not in choices or "32x" not in choices:
            raise ValueError("Need completed tgv32.case and tgv32_shift.case runs for the split test")
        return [choices[n][1] for n in (32, "32x")]
    choices.pop("32x", None)
    if not choices:
        raise ValueError(
            "No full run found. Pass the result directory containing history.csv, initial.json, the saved case and status.json."
        )
    return [choices[n][1] for n in sorted(choices)]


def read_run(folder):
    folder = Path(folder).expanduser().resolve()
    if folder.name == "history.csv":
        folder = folder.parent
    cfg, status = metadata(folder)
    initial = json.loads((folder / "initial.json").read_text())
    h = np.atleast_1d(np.genfromtxt(folder / "history.csv", names=True, delimiter=","))
    steps = cfg["steps"]
    if (
        len(h) != steps
        or not np.array_equal(h["step"], np.arange(1, steps + 1))
        or not np.allclose(h["time"], h["step"] * cfg["dt"], rtol=0, atol=1e-10)
        or np.any(h["step_rel"] > cfg["picard_rtol"] * (1 + 1e-6))
        or np.any(h["order"][1:] != cfg["order"])
        or h["order"][0] != 1
    ):
        raise ValueError(f"Incomplete or inconsistent history in {folder}")
    r = {k: np.r_[float(initial[k]), h[k]] for k in ("energy", "enstrophy", "viscous", "div_rms")}
    r["time"] = np.r_[0.0, h["time"]]
    r["fraction"] = r["energy"] / r["energy"][0]
    # Centre the derivative in time, using a second-order one-sided rule at the ends.
    r["decay"] = -np.gradient(r["energy"], cfg["dt"], edge_order=2)
    if not np.isfinite(np.array(list(r.values()))).all() or not np.allclose(
        h["energy_ratio"], r["fraction"][1:]
    ):
        raise ValueError(f"Check energy normalization or finite values in {folder}")
    n = cfg["N"]
    r.update(
        n=n,
        backend=status["backend"],
        label=f"{n}³ " + ("shifted" if series_key(cfg) == "32x" else "NodalS") + f" ({status['backend']})",
        path=str(folder),
        case=cfg,
    )
    r["key"] = series_key(cfg)
    return r


def peak(r, quantity):
    # Exclude the interpolated field's first-step adjustment when identifying transition.
    valid = np.flatnonzero(r["time"] >= 1.0)
    j = valid[np.argmax(r[quantity][valid])]
    return float(r["time"][j]), float(r[quantity][j])


def metrics(run, dns):
    pt, pk = peak(run, "decay")
    zt, zk = peak(run, "enstrophy")
    t_dns, d_dns = peak(dns, "decay")
    loss = run["energy"][0] - run["energy"][-1]
    visc = run["viscous"]
    integrated = np.sum(np.diff(run["time"]) * 0.5 * (visc[1:] + visc[:-1]))
    out = dict(
        mesh=run.get("key", run["n"]),
        split=run.get("case", {}).get("split", "DNS" if run["n"] == 512 else "mirror"),
        backend=run["backend"],
        K0=run["energy"][0],
        K20=run["energy"][-1],
        fraction20=run["fraction"][-1],
        Z20=run["enstrophy"][-1],
        decay20=run["decay"][-1],
        K20_error_pct=100 * (run["energy"][-1] / dns["energy"][-1] - 1),
        peak_time=pt,
        peak_rate=pk,
        peak_rate_error_pct=100 * (pk / d_dns - 1),
        enstrophy_peak_time=zt,
        enstrophy_peak=zk,
        DNS_peak_time=t_dns,
        K_at_DNS_peak=np.interp(t_dns, run["time"], run["energy"]),
        Z_at_DNS_peak=np.interp(t_dns, run["time"], run["enstrophy"]),
        rate_at_DNS_peak=np.interp(t_dns, run["time"], run["decay"]),
        viscous_at_DNS_peak=np.interp(t_dns, run["time"], run["viscous"]),
        loss_total=loss,
        loss_molecular=integrated,
        loss_residual=loss - integrated,
    )
    # Absolute loss in each interval uses the measured P1 initial energy.
    for label, start, end in (("early", 0., t_dns), ("late", t_dns, 20.)):
        def interval_loss(r):
            begin, finish = np.interp([start, end], r["time"], r["energy"])
            return begin - finish
        out["loss_" + label] = interval_loss(run)
        out["loss_" + label + "_error_pct"] = 100 * (interval_loss(run) / interval_loss(dns) - 1)
    out["loss_total_error_pct"] = 100 * (loss / (dns["energy"][0] - dns["energy"][-1]) - 1)
    for k in TRACK:
        pred = np.interp(dns["time"], run["time"], run[k])
        ref = dns[k]
        idx = dns["time"] >= (1.0 if k == "decay" else 0.0)
        out[k + "_rel_l2_pct"] = 100 * np.linalg.norm((pred - ref)[idx]) / np.linalg.norm(ref[idx])
    return out


def budget(items, output):
    """Separate resolved molecular loss from the total measured energy loss."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    nrows = len(items) - 1
    fig, axes = plt.subplots(
        nrows, 1, figsize=(11, 2.95 + 2.7 * nrows), squeeze=False, sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.092,
        right=0.965,
        top=(0.745 if nrows == 1 else 0.805),
        bottom=(0.225 if nrows == 1 else 0.156),
        hspace=0.30,
    )
    fig.text(
        0.09,
        0.917 if nrows == 1 else 0.94,
        "Where the kinetic energy goes",
        fontsize=18,
        weight="bold",
    )
    dns = items[0]
    pt, pk = peak(dns, "decay")
    for ax, r in zip(axes[:, 0], items[1:]):
        mask = r["time"] >= 0.1
        t = r["time"][mask]
        rate = r["decay"][mask]
        viscous = r["viscous"][mask]
        ax.set_title(r["label"], pad=8)
        ax.plot(
            dns["time"], dns["decay"], ls="--", lw=1.7, color="#192f48", label="DNS total loss rate"
        )
        ax.plot(t, rate, lw=2.25, color="#b44a25", label="Computed total loss rate")
        ax.plot(t, viscous, lw=2.0, color="#007e80", label="Resolved molecular loss rate")
        ax.plot(t, rate - viscous, lw=1.9, color="#7454a6", label="Residual loss rate")
        ax.axhline(0, color="#788b98", lw=0.7)
        ax.axvline(pt, lw=1.0, color="#97a8b6", ls=":")
        ax.set_xlim(0, 20)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ef", lw=0.8)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.set_ylabel("Energy per unit time")
    axes[-1, 0].set_xlabel("Nondimensional time")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.08, 0.894 if nrows == 1 else 0.919),
        columnspacing=1.4,
        fontsize=9,
    )
    fig.text(
        0.09,
        0.062 if nrows == 1 else 0.041,
        "Residual = total − molecular. It includes spatial, temporal and solver effects. Computed rates start at t = 0.1.",
        fontsize=9,
        color="#465f73",
    )
    fig.text(
        0.09,
        0.028 if nrows == 1 else 0.018,
        "DNS   Dairay et al. (2017), Incompact3d, Re = 1,600.",
        fontsize=9,
        color="#52697a",
    )
    fig.savefig(output, dpi=155)
    plt.close(fig)


def chart(items, output, show=False):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter, MaxNLocator

    navy = "#192f48"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": navy,
            "axes.edgecolor": "#b2c0ca",
            "axes.labelcolor": navy,
            "xtick.color": "#445b71",
            "ytick.color": "#445b71",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlecolor": navy,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlesize": 12,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.6))
    fig.subplots_adjust(left=0.079, right=0.967, top=0.815, bottom=0.146, wspace=0.206, hspace=0.39)
    fig.text(0.078, 0.935, "Taylor–Green vortex at Re = 1,600", fontsize=20, weight="bold")
    t_peak, d_peak = peak(items[0], "decay")
    fig.text(
        0.078,
        0.886,
        f"DNS dissipation peaks at t = {t_peak:.2f}.  The thin vertical line marks this time in all panels.",
        fontsize=11,
        color="#506377",
    )
    handles = []
    for i, (ax, k, title) in enumerate(
        zip(
            axs.flat,
            TRACK,
            (
                "Kinetic energy",
                "Fraction of initial energy",
                "Energy dissipation rate",
                "Enstrophy",
            ),
        )
    ):
        ax.set_title(title, pad=9)
        ax.axvline(t_peak, lw=1.1, color="#97a8b6", ls=":", zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ef", lw=0.8)
        for r in items:
            col, style = STYLES[r.get("key", r["n"])]
            # Only the initial 0.1 time units are omitted on the decay panel.
            ix = r["time"] >= (0.1 if k == "decay" else 0.0)
            (line,) = ax.plot(
                r["time"][ix], r[k][ix], color=col, ls=style, lw=2.2, label=r["label"]
            )
            if i == 0:
                handles.append(line)
            ax.plot(20, r[k][-1], "o", color=col, ms=4, clip_on=False)
        ax.set_xlim(0, 20)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        if ax.get_ylim()[0] > 0 or k != "decay":
            ax.set_ylim(bottom=0)
        elif min(r[k][r["time"] >= 0.1].min() for r in items) >= 0:
            ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if k == "fraction":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        if i >= 2:
            ax.set_xlabel("Nondimensional time")
        if k == "decay":
            ax.plot(t_peak, d_peak, "o", color=navy, ms=4)
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.981),
        ncol=len(items),
        frameon=False,
        fontsize=9.5 if len(items) < 4 else 9,
        handlelength=1.9,
        columnspacing=1.0,
    )
    fig.text(
        0.078,
        0.059,
        "Each curve uses its own initial energy for normalization. The rate panel omits t < 0.1 to separate startup.",
        color="#465f73",
    )
    fig.text(
        0.078,
        0.029,
        "Reference   Dairay et al. (2017), Incompact3d DNS, 512³ equivalent grid.    DOI 10.1016/j.jcp.2017.02.035",
        color="#52697a",
        fontsize=9,
    )
    fig.savefig(output, dpi=170)
    if show:
        plt.show()
    plt.close(fig)


def compare(paths, folder=OUT, show=False):
    dns = reference()
    runs = sorted([read_run(path) for path in paths], key=lambda r: r["n"])
    if len(set(r["key"] for r in runs)) != len(runs):
        raise ValueError("Choose one run per mesh and split")
    shifted = any(r["key"] == "32x" for r in runs)
    if shifted and any(r["n"] != 32 for r in runs):
        raise ValueError("Use --split to compare the two 32³ meshes separately")
    if len(runs) > 1:
        diff = [k for k in MATCH if any(r["case"][k] != runs[0]["case"][k] for r in runs[1:])]
        if diff and shifted:
            raise ValueError("Split test requires matching controls. Check " + ", ".join(diff))
        if diff:
            print("Warning, controls differ between meshes:", ", ".join(diff), flush=True)
    items = [dns, *runs]
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    rows = [metrics(r, dns) for r in items]
    for r in items:
        print(r["label"], r["path"])
    print("mesh       K(0)     K(20)   retained   K20 err   peak t   peak rate    peak Z")
    for row in rows:
        print(
            "{mesh!s:>4}   {K0:8.6f}  {K20:8.6f}   {fraction20:7.2%}  {K20_error_pct:+7.2f}%   {peak_time:6.2f}   {peak_rate:9.6f}  {enstrophy_peak:8.4f}".format(
                **row
            )
        )
    print("At the DNS peak   t = %.2f" % rows[0]["DNS_peak_time"])
    print("mesh     energy       decay      enstrophy   rate error  enstrophy error")
    for r in rows:
        e = 100 * (r["rate_at_DNS_peak"] / rows[0]["rate_at_DNS_peak"] - 1)
        z = 100 * (r["Z_at_DNS_peak"] / rows[0]["Z_at_DNS_peak"] - 1)
        print(
            f'{r["mesh"]!s:>4}   {r["K_at_DNS_peak"]:.7f}   {r["rate_at_DNS_peak"]:.7f}   {r["Z_at_DNS_peak"]:9.5f}     {e:+7.2f}%    {z:+7.2f}%'
        )
    print("Kinetic energy lost before and after the DNS peak, relative to the DNS losses")
    print("mesh     early     error       late     error      total     error")
    for r in rows:
        print(("{mesh!s:>4}  {loss_early:9.6f} {loss_early_error_pct:+7.2f}%  "
               "{loss_late:9.6f} {loss_late_error_pct:+7.2f}%  "
               "{loss_total:9.6f} {loss_total_error_pct:+7.2f}%").format(**r))
    if shifted and len(runs) == 2:
        base, alt = sorted(rows[1:], key=lambda r: r["mesh"] == "32x")
        print("32x = shift the mirrored tet pattern by one cube along x. Changes vs 32³ baseline")
        for field in ("peak_time", "peak_rate", "enstrophy_peak", "loss_early", "K20"):
            print(f"  {field:20s} {alt[field] - base[field]:+.7f}   {100*(alt[field]/base[field]-1):+.2f}%")
    with (folder / "metrics.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Sample the solutions on the 1,001 DNS times. No endpoint extrapolation.
    data = {"time": dns["time"]}
    for r in items:
        for k in (*TRACK, "viscous"):
            data[f"{k}_{r.get('key', r['n'])}"] = np.interp(dns["time"], r["time"], r[k])
    np.savetxt(
        folder / "curves.csv",
        np.column_stack(list(data.values())),
        header=",".join(data),
        comments="",
        delimiter=",",
        fmt="%.12g",
    )
    (folder / "runs.json").write_text(
        json.dumps(
            [dict(path=r["path"], backend=r["backend"], case=r["case"]) for r in runs], indent=2
        )
        + "\n"
    )
    output = folder / "tgv_dns.png"
    chart(items, output, show)
    budget(items, folder / "energy_budget.png")
    print("Plot", output, flush=True)
    return rows


def compare_auto(prefer=None, show=False, folder=None, split=False):
    dest = folder or (ROOT / "comparison_split" if split else OUT)
    return compare(discover(prefer, split), dest, show)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "runs",
        nargs="*",
        type=Path,
        help="one full result directory per mesh, or default to automatic discovery",
    )
    p.add_argument("--show", action="store_true", help="open the plot after saving it")
    p.add_argument("--out", type=Path)
    p.add_argument("--split", action="store_true", help="compare the two 32³ diagonal patterns")
    args = p.parse_args()
    try:
        if args.runs:
            if args.split:
                p.error("Use either --split or explicit paths")
            folders = [p.parent if p.name == "history.csv" else p for p in args.runs]
            shifted = any(series_key(metadata(p)[0]) == "32x" for p in folders)
            compare(folders, args.out or (ROOT / "comparison_split" if shifted else OUT), args.show)
        else:
            compare_auto(show=args.show, folder=args.out, split=args.split)
    except (OSError, KeyError, ValueError) as e:
        p.error(str(e))
