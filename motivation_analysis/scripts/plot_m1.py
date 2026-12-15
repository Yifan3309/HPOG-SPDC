#!/usr/bin/env python3
"""Plot combined real k-sweep (frozen k=0/1 + new k=4)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
IN = os.path.join(MA, "results", "m1_combined.json")
FIG = os.path.join(MA, "figures")

STYLE = {
    "xfb_text_encrypt": ("encrypt", "#0072B2", "o", "-"),
    "fb_matmul": ("matmul", "#E69F00", "s", "--"),
    "xfb_multimedia_resnet": ("resnet", "#009E73", "^", ":"),
}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def main():
    if not os.path.exists(IN):
        raise SystemExit(f"missing {IN}; run scripts/m1_combine.py first")
    d = json.load(open(IN))
    ks = [0, 1, 4]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for fn, r in d["functions"].items():
        if fn not in STYLE:
            continue
        label, color, mk, ls = STYLE[fn]
        y = [r["k0"]["reward"], r["k1"]["reward"], r["k4"]["reward"]]
        axes[0].plot(ks, y, ls, marker=mk, color=color, ms=4, lw=1.2, label=label)
        s = [r["k0"]["success"], r["k1"]["success"], r["k4"]["success"]]
        axes[1].plot(ks, s, ls, marker=mk, color=color, ms=4, lw=1.2, label=label)
    for ax, ylab, title in (
        (axes[0], "reward vs. 0-probe history", "(a) quality"),
        (axes[1], "success rate", "(b) availability"),
    ):
        ax.set_xlabel("probes per window $k$")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xticks(ks)
        ax.axhline(1.0 if ax is axes[1] else 0.0, color="black", lw=0.5, ls="--")
    axes[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_k_curve_real.{ext}"), dpi=300)
    print("wrote", os.path.relpath(FIG, ROOT))


if __name__ == "__main__":
    main()
