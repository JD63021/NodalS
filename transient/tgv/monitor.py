#!/usr/bin/env python3
"""Live monitor for a running or saved TGV case. Reads CSV files only."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
NAVY = "#12324a"
BLUE = "#2364ba"
ORANGE = "#c75821"
GREEN = "#008475"
PURPLE = "#7653ac"
GREY = "#516a80"


def records(path):
    if not path.exists():
        return []
    text = path.read_text()
    # A refresh may observe a partial last line.
    end = text.rfind("\n")
    if end < 0:
        return []
    return list(csv.DictReader(io.StringIO(text[: end + 1])))


def select(path=None):
    if path:
        return Path(path).resolve()
    for item in sorted(
        (ROOT / "results").glob("tgv*_*/status.json"),
        key=lambda p: p.parent.name.split("_", 1)[1],
        reverse=True,
    ):
        if (item.parent / "initial.json").exists():
            return item.parent
    raise SystemExit("No run yet. Start run.py first.")


class Dashboard:
    def __init__(self, plt, folder):
        from matplotlib.patches import Rectangle

        self.plt = plt
        self.folder = folder
        self.config = json.loads(next(folder.glob("tgv*.case")).read_text())
        self.dns = None
        if self.config["Re"] == 1600:
            from compare_dns import reference

            self.dns = reference()
        self.initial = json.loads((folder / "initial.json").read_text())
        plt.rcParams.update(
            {
                "font.size": 10,
                "text.color": NAVY,
                "axes.labelcolor": GREY,
                "xtick.color": GREY,
                "ytick.color": GREY,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#b0bfc9",
                "lines.linewidth": 2.0,
                "axes.titlecolor": NAVY,
                "axes.titleweight": "bold",
                "axes.titlesize": 11,
                "axes.titlelocation": "left",
            }
        )
        self.fig, axs = plt.subplots(3, 2, figsize=(12.5, 8.35), facecolor="#f4f7fa")
        self.axes = axs.ravel()
        self.fig.subplots_adjust(
            top=0.786, bottom=0.085, left=0.075, right=0.968, hspace=0.65, wspace=0.20
        )
        self.fig.canvas.manager.set_window_title("NodalS   /   Taylor–Green   /   " + folder.name)
        self.fig.text(0.05, 0.946, "Taylor–Green vortex", fontsize=19, weight="bold")
        self.fig.text(
            0.95,
            0.95,
            f"{self.config['N']}³    /    {self.config.get('split', 'mirror')}    /    Re {self.config['Re']:g}    /    Δt {self.config['dt']:g}    /    {self.config['solver'].upper()}",
            ha="right",
            color=GREY,
            fontsize=11,
        )
        self.info = self.fig.text(0.05, 0.893, "", weight="bold", fontsize=11)
        self.counter = self.fig.text(0.95, 0.893, "", ha="right", fontsize=11)
        self.fig.add_artist(
            Rectangle((0.05, 0.869), 0.90, 0.007, transform=self.fig.transFigure, color="#dce6ee")
        )
        self.bar = Rectangle((0.05, 0.869), 0, 0.007, transform=self.fig.transFigure, color=GREEN)
        self.fig.add_artist(self.bar)
        self.footer = self.fig.text(0.05, 0.017, "", color=GREY, fontsize=9)
        self.fig.text(0.95, 0.017, "Space   pause / resume", ha="right", fontsize=9, color=GREY)
        self.paused = False
        self.signature = None
        self.fig.canvas.mpl_connect("key_press_event", self.key)

    def key(self, event):
        if event.key == " ":
            self.paused = not self.paused
            self.fig.canvas.manager.set_window_title(
                ("Paused   /   " if self.paused else "") + "NodalS   /   " + self.folder.name
            )
            if not self.paused:
                self.refresh()

    def refresh(self):
        from matplotlib.ticker import MaxNLocator

        if self.paused:
            return
        folder = self.folder
        sig = tuple(
            (folder / k).stat().st_mtime_ns if (folder / k).exists() else 0
            for k in ("history.csv", "iterations.csv", "status.json")
        )
        if sig == self.signature:
            return
        status = json.loads((folder / "status.json").read_text())
        history = records(folder / "history.csv")
        trace = records(folder / "iterations.csv")
        config = self.config

        def column(key, rows=history):
            return np.array([float(r[key]) for r in rows])

        last = history[-1] if history else {}
        step = int(last.get("step", 0))
        total = config["steps"]
        self.info.set_text(
            f"{status['backend']}   •   {status['status']}    |    Step {step:,} / {total:,}    |    t = {step*config['dt']:.4f}    |    BDF{last.get('order',1)}"
        )
        self.info.set_color(ORANGE if status["status"] in ("Failed", "Stopped") else NAVY)
        self.counter.set_text(
            f"Picard {last.get('picard','–')}     FGMRES {last.get('fgmres','–')}     VTUs {status['vtu_count']}     PVD through {status['pvd_step']}"
        )
        self.bar.set_width(0.90 * step / total)
        self.footer.set_text(
            (
                status.get("message")
                or (
                    folder.name
                    + "    /    Native solver  %.2f ms per step"
                    % (1000 * float(last.get("seconds", 0)))
                )
            )[:112]
        )
        for i, (ax, title) in enumerate(
            zip(
                self.axes,
                (
                    "Accepted residuals",
                    "Relative convergence",
                    "Picard corrections",
                    "Iterations per step",
                    "Kinetic energy",
                    "Enstrophy",
                ),
            )
        ):
            ax.clear()
            ax.set_title(title, pad=8)
            ax.grid(axis="y", color="#e2eaf1", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.margins(x=0.025, y=0.12)
            if i < 3:
                ax.set_yscale("log")
            else:
                ax.ticklabel_format(axis="y", useOffset=False)
            if i == 2:
                ax.set_xlabel("Correction number")
            elif i < 4:
                ax.set_xlabel("Accepted step")
            else:
                ax.set_xlabel("Time")
            if i < 4:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        res, rat, inner, counts, kin, enst = self.axes

        def positive(x):
            return np.maximum(x, 1.0e-18)

        marker = "." if step < 35 else None
        x = column("step")
        if history:
            for key, label, col in [("mom", "Momentum", BLUE), ("cont", "Continuity", ORANGE)]:
                res.plot(x, positive(column(key)), label=label, marker=marker, color=col)
            for key, label, col in [
                ("step_rel", "Nonlinear", GREEN),
                ("worst_linear", "Worst linear", PURPLE),
            ]:
                rat.plot(x, positive(column(key)), label=label, marker=marker, color=col)
            for key, label, col in [("picard", "Picard", GREEN), ("fgmres", "FGMRES", BLUE)]:
                counts.plot(
                    x, column(key), label=label, marker=marker, drawstyle="steps-mid", color=col
                )
            counts.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            counts.set_ylim(bottom=0)
            res.legend(frameon=False, ncol=2, fontsize=8, loc="best")
            counts.legend(frameon=False, ncol=2, fontsize=8, loc="best")
        for ax in [rat, inner]:
            ax.axhline(config["picard_rtol"], color=GREY, ls="--", lw=1.3, label="Step tolerance")
        if config["picard_rtol"] != config["linear_tol"]:
            rat.axhline(
                config["linear_tol"], color=PURPLE, ls=":", lw=1.3, label="Linear tolerance"
            )
        rat.legend(frameon=False, fontsize=8, ncol=2, loc="best")
        if trace:
            recent = int(trace[-1]["step"])
            for s in range(max(1, recent - 3), recent + 1):
                part = [r for r in trace[-(config["picard"] + 1) * 4 :] if int(r["step"]) == s]
                hot = s == recent
                inner.plot(
                    column("correction", part),
                    positive(column("step_rel", part)),
                    color=ORANGE if hot else "#a6bfd5",
                    marker="o",
                    ms=4,
                    lw=2.3 if hot else 1.4,
                    label=f"Step {s}" if hot else None,
                )
            inner.legend(frameon=False, fontsize=8, ncol=2, loc="best")
        t = np.r_[0, column("time")]
        for ax, k, col in [(kin, "energy", BLUE), (enst, "enstrophy", GREEN)]:
            values = np.r_[self.initial[k], column(k)]
            ax.plot(t, values, color=col, marker=marker, label=f"{config['N']}³")
            if self.dns is not None:
                line_time = self.dns["time"]
                dates = line_time[line_time <= t[-1]]
                if t[-1] <= line_time[-1] and dates[-1] < t[-1]:
                    dates = np.r_[dates, t[-1]]
                ax.plot(
                    dates,
                    np.interp(dates, line_time, self.dns[k]),
                    ls="--",
                    lw=1.65,
                    color=NAVY,
                    label="512³ DNS",
                )
                ax.legend(frameon=False, ncol=2, fontsize=8, loc="best")
            ax.set_title(f"{values[-1]:.7g}", loc="right", color=col, pad=8)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        self.signature = sig
        self.fig.canvas.draw_idle()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, nargs="?")
    p.add_argument("--png", action="store_true", help="write a snapshot without a GUI")
    args = p.parse_args()
    folder = select(args.run)
    if not (folder / "initial.json").exists():
        raise SystemExit("Choose a TGV results folder with initial.json")
    import matplotlib

    if args.png:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    view = Dashboard(plt, folder)
    view.refresh()
    if args.png or matplotlib.get_backend().lower() == "agg":
        out = folder / "monitor.png"
        view.fig.savefig(out, dpi=125)
        print("Saved", out)
        if not args.png:
            print(
                "No interactive Matplotlib backend. Use a desktop Python with Tk or Qt.",
                file=sys.stderr,
            )
        return
    timer = view.fig.canvas.new_timer(interval=int(1000 * view.config["monitor_seconds"]))
    timer.add_callback(view.refresh)
    timer.start()
    plt.show()


if __name__ == "__main__":
    main()
