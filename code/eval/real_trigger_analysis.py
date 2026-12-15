#!/usr/bin/env python3
"""Paired analysis for the corrected-scoring trigger campaign.

Usage:
  .venv-gate/bin/python code/eval/real_trigger_analysis.py \
      --dir results/realtime_fix --tag pilot

For each function and policy it reports:
  - mean reward and paired delta vs calibrated_history / prior_history,
  - window bootstrap 95% CI and a session-cluster sensitivity interval,
  - probes per window, deployments per episode, failed-window rate.

The script only reads JSON rows; it never touches OpenWhisk.
"""
import argparse
import glob
import json
import os
import statistics

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def load_rows(path):
    d = json.load(open(path))
    rows = [r for r in d["rows"] if "session" in r]
    by = {}
    for r in rows:
        by.setdefault(r["policy"], {})[(r["session"], r["t"])] = r
    return d, by


def paired(by, base, pol):
    keys = sorted(set(by.get(base, {})) & set(by.get(pol, {})))
    return [by[pol][k]["reward"] - by[base][k]["reward"] for k in keys]


def boot_ci(vals, n=2000, seed=0):
    if not vals:
        return [None, None]
    rng = np.random.default_rng(seed)
    a = np.asarray(vals, dtype=float)
    means = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def session_ci(by, base, pol):
    keys = sorted(set(by.get(base, {})) & set(by.get(pol, {})))
    per = {}
    for k in keys:
        per.setdefault(k[0], []).append(by[pol][k]["reward"] - by[base][k]["reward"])
    if len(per) < 2:
        return [None, None]
    s = np.array([np.mean(v) for v in per.values()])
    # coarse sensitivity: t-style interval over session means
    se = s.std(ddof=1) / np.sqrt(len(s))
    return [round(float(s.mean() - 1.96 * se), 4),
            round(float(s.mean() + 1.96 * se), 4)]


def summarize(by, base, pol):
    vals = paired(by, base, pol)
    keys = sorted(set(by.get(base, {})) & set(by.get(pol, {})))
    rows = [by[pol][k] for k in keys]
    n_win = max(len(keys), 1)
    sess = sorted(set(k[0] for k in keys))
    # per-episode counters: last window of each session
    probes = 0
    deploys = 0
    for s in sess:
        sk = [k for k in keys if k[0] == s]
        if not sk:
            continue
        last = by[pol][max(sk, key=lambda k: k[1])]
        probes += last.get("probe_invocations") or 0
        deploys += last.get("deploy_count") or 0
    return {
        "n_windows": len(vals),
        "mean_reward": round(float(np.mean([r["reward"] for r in rows])), 4) if rows else None,
        "delta_mean": round(float(np.mean(vals)), 4) if vals else None,
        "delta_ci95": boot_ci(vals),
        "delta_session_ci": session_ci(by, base, pol),
        "probes_per_window": round(probes / n_win, 3),
        "deploys_per_episode": round(deploys / max(len(sess), 1), 2),
        "fail_window_rate": round(float(np.mean([1 if r["success"] < 0.5 else 0 for r in rows])), 3)
        if rows else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "results", "realtime_fix"))
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "paper",
                                                  "real_trigger_paired.json"))
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dir, f"ow_c_{a.tag}_*_sine.json")))
    if not files:
        files = sorted(glob.glob(os.path.join(a.dir, "ow_c_*_sine.json")))
    result = {}
    for path in files:
        d, by = load_rows(path)
        fn = d["function"]
        result[fn] = {"policies": sorted(by), "summaries": {}}
        print(f"\n== {fn} ==")
        for base in ("calibrated_history", "prior_history"):
            if base not in by:
                continue
            print(f"  baseline {base}")
            for pol in sorted(by):
                if pol == base:
                    continue
                s = summarize(by, base, pol)
                result[fn]["summaries"].setdefault(pol, {})[base] = s
                dm = s["delta_mean"]
                dm_s = f"{dm:+.4f}" if dm is not None else "NA"
                print(f"    {pol:22s} d={dm_s} "
                      f"CI={s['delta_ci95']} sessCI={s['delta_session_ci']} "
                      f"probes/w={s['probes_per_window']:.2f} "
                      f"dep/ep={s['deploys_per_episode']:.1f} "
                      f"fail={s['fail_window_rate']:.2f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
