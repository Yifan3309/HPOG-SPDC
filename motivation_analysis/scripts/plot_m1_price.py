#!/usr/bin/env python3
"""Optimal probe budget vs probe price, from the combined real k-sweep."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
IN = os.path.join(MA, "results", "m1_combined.json")
FIG = os.path.join(MA, "figures")

NAMES = {
    "xfb_text_encrypt": "encrypt",
    "fb_matmul": "matmul",
    "xfb_multimedia_resnet": "resnet",
}
XMAX = {"xfb_text_encrypt": 0.13, "fb_matmul": 0.04, "xfb_multimedia_resnet": 0.04}
C0, C1, C4 = "#555555", "#0072B2", "#E69F00"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def main():
    d = json.load(open(IN))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    for ax, (fn, r) in zip(axes, d["functions"].items()):
        xmax = XMAX[fn]
        lam = np.linspace(0, xmax, 500)
        r0 = r["k0"]["reward"]
        r1, p1 = r["k1"]["reward"], r["k1"]["probes_per_window"]
        r4, p4 = r["k4"]["reward"], r["k4"]["probes_per_window"]
        y0 = np.full_like(lam, r0)
        y1 = r1 - lam * p1
        y4 = r4 - lam * p4
        ax.plot(lam, y0, color=C0, lw=1.2, label="k=0 (calibrated)")
        ax.plot(lam, y1, "--", color=C1, lw=1.2, label="k=1 (naive)")
        ax.plot(lam, y4, ":", color=C4, lw=1.7, label="k=4 (dense)")

        vals = np.vstack([y0, y1, y4])
        opt = np.argmax(vals, axis=0)
        for i in range(1, len(lam)):
            if opt[i] != opt[i - 1]:
                ax.axvline(lam[i], color="#888888", lw=0.8, ls="--")
        # region labels at the top (axes-fraction y, data x)
        start = 0
        while start < len(lam):
            end = start
            while end + 1 < len(lam) and opt[end + 1] == opt[start]:
                end += 1
            mid = 0.5 * (lam[start] + lam[end])
            ax.text(mid, 0.98, f"k*={[0, 1, 4][opt[start]]}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=6.5,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))
            start = end + 1

        ymin = min(y1.min(), y4.min(), y0.min())
        ymax = max(y1.max(), y4.max(), y0.max())
        ax.set_ylim(ymin - 0.02, ymax + 0.035)
        ax.set_title(NAMES.get(fn, fn))
        ax.set_xlabel(r"probe price $\lambda$ (reward units)")
        ax.set_xlim(0, xmax)
    axes[0].set_ylabel(r"mean reward $-\ \lambda\cdot$probes")
    axes[0].legend(frameon=False, loc="lower left", fontsize=6.5)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_price_kstar.{ext}"), dpi=300)
    print("wrote", os.path.relpath(FIG, ROOT))


if __name__ == "__main__":
    main()
