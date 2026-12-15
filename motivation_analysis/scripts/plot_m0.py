#!/usr/bin/env python3
"""Plot M0 findings from results/m0_replay.json (no new measurements)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
IN = os.path.join(MA, "results", "m0_replay.json")
FIG = os.path.join(MA, "figures")

C_A = "#0072B2"
C_L = "#E69F00"
C_R = "#999999"
C_T = "#222222"

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SHORT = {
    "fb_matmul": "matmul",
    "fb_face_detection": "face",
    "sebs_110_dynamic_html": "sebs",
    "xfb_text_encrypt": "encrypt",
    "xfb_multimedia_resnet": "resnet",
}


def fig_harm(d):
    fns = list(d["real"]["functions"])
    labels = [SHORT.get(f, f) for f in fns]
    cA, cL, res, tot = [], [], [], []
    for f in fns:
        p = d["real"]["functions"][f]["policies"]["probe_random_order"]
        cA.append(p["contrib_availability"])
        cL.append(p["contrib_latency"])
        res.append(p["residual_cost_sla"])
        tot.append(p["delta_reward"])

    x = np.arange(len(fns))
    w = 0.26
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.bar(x - w, cA, w, color=C_A, label=r"availability ($0.30\Delta A$)")
    ax.bar(x, cL, w, color=C_L, hatch="//", edgecolor="white",
           label=r"latency ($0.35\Delta L$)")
    ax.bar(x + w, res, w, color=C_R, hatch="..", edgecolor="white",
           label=r"residual ($C,S$, p95)")
    ax.plot(x, tot, "D", color=C_T, ms=4, label=r"total $\Delta R$")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$\Delta$ reward vs. 0-probe history")
    ax.set_ylim(-0.40, 0.16)
    ax.legend(frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.20), handletextpad=0.35,
              columnspacing=0.8, fontsize=6.5)
    ax.annotate("succ 0.50", xy=(4, -0.349), xytext=(2.95, -0.335),
                fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate("succ 0.71", xy=(0, -0.0331), xytext=(0.45, -0.10),
                fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.6))
    fig.subplots_adjust(bottom=0.31, left=0.17, right=0.98, top=0.97)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_harm_decomp.{ext}"), dpi=300)
    plt.close(fig)


def fig_kcurve(d):
    pts = d["sim"]["scenarios"]["std"]["families"]["rule_probe"]["points"]
    k = [p["k"] for p in pts]
    r = [p["reward"] for p in pts]
    q = [p["q0"] for p in pts]

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(k, r, "-o", color=C_A, ms=4, label="reward (with $0.01$/probe)")
    ax.plot(k, q, "--s", color=C_L, ms=4, label="$q_0$ (price = 0)")
    ax.set_xlabel("probes per window $k$")
    ax.set_ylabel("per-window value (std scenario)")
    ax.set_title("Simulator: dense probing is wasteful, not harmful", fontsize=8)
    ax.set_xticks(k)
    ax.annotate(r"$k^*=4$ (reward)", xy=(4, r[3]), xytext=(4.2, r[3] - 0.06),
                fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate(r"$q_0$ still rising", xy=(8, q[-1]), xytext=(5.0, q[-1] + 0.01),
                fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.legend(frameon=False, loc="lower right")
    ax.set_ylim(min(min(r), min(q)) - 0.03, max(max(r), max(q)) + 0.03)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_k_curve.{ext}"), dpi=300)
    plt.close(fig)


def main():
    d = json.load(open(IN))
    os.makedirs(FIG, exist_ok=True)
    fig_harm(d)
    fig_kcurve(d)
    print("wrote", os.path.relpath(FIG, ROOT))


if __name__ == "__main__":
    main()
