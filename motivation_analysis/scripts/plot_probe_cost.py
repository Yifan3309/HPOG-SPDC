#!/usr/bin/env python3
"""Cost-only figure: cold-start externality and probe time vs. probe rate.

Two panels, 5-function policy averages.  Curves are 2-parameter fits:
cold = A*(1-exp(-k/tau)), time = c*k^alpha.  R^2 is reported in each panel;
the fits are summaries of four policy points, not measured continuous curves.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
IN = os.path.join(MA, "results", "probe_cost.json")
FIG = os.path.join(MA, "figures")

ORDER = ["history", "residual", "random", "dense"]
LABEL = {
    "history": "history",
    "residual": "residual",
    "random": "random",
    "dense": "dense",
}
COLOR = {
    "history": "#555555",
    "residual": "#009E73",
    "random": "#0072B2",
    "dense": "#E69F00",
}
MARKER = {"history": "*", "residual": "o", "random": "s", "dense": "^"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.45,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "lines.markersize": 5.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _cold_curve(fit, xmax=4.0, n=300):
    xs = np.linspace(0.0, xmax, n)
    return xs, fit["A"] * (1.0 - np.exp(-xs / fit["tau"]))


def _time_curve(fit, xmax=4.0, n=300):
    xs = np.linspace(0.0, xmax, n)
    return xs, fit["c"] * np.power(xs, fit["alpha"])


def _points(ax, x, y, yerr, names):
    for xi, yi, ei, name in zip(x, y, yerr, names):
        ax.errorbar(xi, yi, yerr=[[max(0.0, yi - ei[0])],
                                  [max(0.0, ei[1] - yi)]],
                    fmt="none", ecolor=COLOR[name], elinewidth=0.7,
                    capsize=1.6, capthick=0.7, alpha=0.85, zorder=2)
        ax.scatter([xi], [yi], s=34, marker=MARKER[name],
                   color=COLOR[name], edgecolors="white", linewidths=0.35,
                   zorder=3)


def main():
    d = json.load(open(IN))
    p = d["policies"]
    fits = d["fits"]
    x = np.array([p[n]["k_mean"] for n in ORDER], dtype=float)
    cold = np.array([p[n]["dcold_pp_mean"] for n in ORDER], dtype=float)
    cold_ci = np.array([p[n]["dcold_pp_ci95"] for n in ORDER], dtype=float)
    ps = np.array([p[n]["probe_s_mean"] for n in ORDER], dtype=float)
    ps_ci = np.array([p[n]["probe_s_ci95"] for n in ORDER], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), sharex=True)
    ax = axes[0]

    xs, ys = _cold_curve(fits["cold"])
    ax.plot(xs, ys, color="#222222", lw=1.0, zorder=1)
    _points(ax, x, cold, cold_ci, ORDER)
    ax.axhline(0.0, color="#777777", lw=0.7, ls="--", zorder=0)
    ax.set_title("(a) Cold-start externality")
    ax.set_ylabel(r"$\Delta$ cold-start share vs. history (pp)")
    ax.set_ylim(-2.0, 18.5)
    ax.set_xlim(-0.12, 4.25)
    ax.set_xticks([0, 1, 2, 3, 4])
    handles = [
        Line2D([], [], marker=MARKER[n], color=COLOR[n], linestyle="none",
               markersize=4.2, markeredgecolor="white", markeredgewidth=0.3,
               label=f"{LABEL[n]} (mean k={x[i]:.2f})" if n == "residual"
               else f"{LABEL[n]} (k={x[i]:.0f})")
        for i, n in enumerate(ORDER)
    ]
    ax.legend(handles=handles, loc="lower right", ncol=2, fontsize=6.4,
              handletextpad=0.35, columnspacing=0.8, borderaxespad=0.2)
    ax.text(0.98, 0.97,
            f"A={fits['cold']['A']:.1f}, $\\tau$={fits['cold']['tau']:.2f}\n"
            f"$R^2$={fits['cold']['r2']:.4f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3,
            color="#333333")

    ax = axes[1]
    xs, ys = _time_curve(fits["time"])
    ax.plot(xs, ys, color="#222222", lw=1.0, zorder=1)
    _points(ax, x, ps, ps_ci, ORDER)
    ax.axhline(5.0, color="#777777", lw=0.8, ls="--", zorder=0)
    ax.text(4.18, 5.6, "one 5-s window", ha="right", va="bottom",
            fontsize=6.4, color="#555555")
    ax.set_title("(b) Probe time")
    ax.set_ylabel("probe time per 5-s window (s)")
    ax.set_ylim(0.0, 38.0)
    ax.set_xlim(-0.12, 4.25)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("mean probes per window (5-function average)")
    ax.text(0.03, 0.97,
            f"c={fits['time']['c']:.2f}, $\\alpha$={fits['time']['alpha']:.2f}\n"
            f"$R^2$={fits['time']['r2']:.4f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.3,
            color="#333333")

    fig.subplots_adjust(wspace=0.30)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_probe_cost.{ext}"), dpi=300)
    print("wrote", os.path.relpath(os.path.join(FIG, "fig_probe_cost.pdf"), ROOT))


if __name__ == "__main__":
    main()
