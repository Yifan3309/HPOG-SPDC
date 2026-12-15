#!/usr/bin/env python3
"""Summarize residual-PPO training-budget sweep metadata.

Reads results/ext/models/sweep_<steps>_s<seed>/metadata.json and writes
CSV/JSON summaries next to the sweep directories.

Usage:
  ./.venv-gate/bin/python code/experiments/summarize_rl_residual_sweep.py
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _parity_means(parity):
    if not parity:
        return {}
    out = {}
    for sname in ("std", "bias"):
        ds = [v[sname]["delta"] for v in parity.values() if sname in v]
        out[f"parity_{sname}_mean"] = round(_mean(ds), 4)
    resnet = parity.get("xfb_multimedia_resnet", {})
    out["parity_resnet_bias"] = resnet.get("bias", {}).get("delta")
    return out


def summarize(root):
    rows = []
    for meta_path in sorted(glob.glob(os.path.join(root, "sweep_*_s*", "metadata.json"))):
        m = re.search(r"sweep_(\d+)_s(\d+)", meta_path)
        if not m:
            continue
        budget, seed_arg = int(m.group(1)), int(m.group(2))
        meta = json.load(open(meta_path))
        for seed_key, model in meta.get("models", {}).items():
            hist = model.get("eval_history") or []
            if not hist:
                continue
            best = max(hist, key=lambda x: x["score"])
            final = hist[-1]
            row = {
                "budget": budget,
                "seed": int(seed_key),
                "train_seconds": model.get("train_seconds"),
                "evals": len(hist),
                "best_step": best["timesteps"],
                "best_score": best["score"],
                "best_std": best["summary"]["std"]["delta_mean"],
                "best_bias": best["summary"]["bias"]["delta_mean"],
                "best_r4": best["summary"]["r4"]["delta_mean"],
                "best_probe_std": best["summary"]["std"]["probe_rate_mean"],
                "best_probe_bias": best["summary"]["bias"]["probe_rate_mean"],
                "final_step": final["timesteps"],
                "final_score": final["score"],
                "final_std": final["summary"]["std"]["delta_mean"],
                "final_bias": final["summary"]["bias"]["delta_mean"],
                "final_r4": final["summary"]["r4"]["delta_mean"],
                "final_probe_std": final["summary"]["std"]["probe_rate_mean"],
                "final_probe_bias": final["summary"]["bias"]["probe_rate_mean"],
            }
            row.update(_parity_means(meta.get("parity_sine_seed0")))
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results", "ext", "models"))
    ap.add_argument("--csv", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = summarize(a.root)
    if not rows:
        raise SystemExit(f"no sweep metadata under {a.root}")
    csv_path = a.csv or os.path.join(a.root, "sweep_summary.csv")
    json_path = a.json or os.path.join(a.root, "sweep_summary.json")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    agg = defaultdict(list)
    for r in rows:
        agg[r["budget"]].append(r)
    summary = {}
    for budget, rs in sorted(agg.items()):
        keys = ("best_score", "best_std", "best_bias", "best_r4",
                "best_probe_std", "best_probe_bias",
                "final_score", "final_std", "final_bias",
                "parity_std_mean", "parity_bias_mean")
        summary[str(budget)] = {
            k: round(_mean([r[k] for r in rs if r.get(k) is not None]), 4)
            for k in keys
        }
        summary[str(budget)]["n_seeds"] = len(rs)
        summary[str(budget)]["mean_best_step"] = round(
            _mean([r["best_step"] for r in rs]), 1)
        summary[str(budget)]["mean_evals"] = round(_mean([r["evals"] for r in rs]), 1)
    json.dump({"rows": rows, "by_budget": summary},
              open(json_path, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"{'budget':>8} {'n':>2} {'best_step':>9} {'best_score':>10} "
          f"{'best_std':>9} {'best_bias':>9} {'best_r4':>8} "
          f"{'probe_s/b':>10} {'final_score':>11} {'parity_s/b':>12}")
    for budget, s in summary.items():
        print(f"{budget:>8} {s['n_seeds']:>2} {s['mean_best_step']:>9.0f} "
              f"{s['best_score']:>+10.4f} {s['best_std']:>+9.4f} "
              f"{s['best_bias']:>+9.4f} {s['best_r4']:>+8.4f} "
              f"{s['best_probe_std']:>4.2f}/{s['best_probe_bias']:<4.2f} "
              f"{s['final_score']:>+11.4f} "
              f"{s['parity_std_mean']:>+6.3f}/{s['parity_bias_mean']:>+6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
