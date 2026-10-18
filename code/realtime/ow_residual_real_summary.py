#!/usr/bin/env python3
"""残差 PPO 真机结果汇总：配对 bootstrap + probe/action 统计。

只读 results/ext/realtime/ow_<tag>_<fn>_sine.json，写 results/ext/rl_residual_real_summary.json。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FUNCS = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
         "xfb_text_encrypt", "xfb_multimedia_resnet"]
BASE = "history_correct"
BOOT = 2000


def boot_ci(xs, n=BOOT, seed=0):
    xs = [float(x) for x in xs]
    if not xs:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    a = np.asarray(xs)
    means = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)])
    means.sort()
    return float(means[int(0.025 * n)]), float(means[int(0.975 * n)])


def mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def load(fn, outdir, tag):
    path = os.path.join(outdir, f"ow_{tag}_{fn}_sine.json")
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def episode_count(rows, policy, key):
    last = {}
    for r in rows:
        if r.get("policy") != policy:
            continue
        s = r.get("session", 0)
        if s not in last or r["t"] > last[s]["t"]:
            last[s] = r
    return [float(r.get(key, 0) or 0) for r in last.values()]


def analyse(fn, d):
    rows = d["rows"]
    windows = d["windows"]
    pols = []
    for r in rows:
        if r["policy"] not in pols:
            pols.append(r["policy"])
    by = {}
    for r in rows:
        by.setdefault((r.get("session", 0), r["t"]), {})[r["policy"]] = r
    keys = sorted(by)

    out = {"windows": windows, "policies": {}, "paired": {}}
    for pol in pols:
        rr = [by[k][pol]["reward"] for k in keys if pol in by[k]]
        ss = [by[k][pol]["success"] for k in keys if pol in by[k]]
        ll = [by[k][pol]["mean_lat_ms"] for k in keys if pol in by[k]
              and by[k][pol].get("mean_lat_ms") is not None]
        pr = episode_count(rows, pol, "probe_invocations")
        dp = episode_count(rows, pol, "deploy_count")
        out["policies"][pol] = {
            "reward": round(mean(rr), 4), "success": round(mean(ss), 4),
            "lat_ms": round(mean(ll), 1) if ll else None,
            "probes_per_ep": round(mean(pr), 2),
            "deploys_per_ep": round(mean(dp), 2),
            "probe_rate": round(mean(pr) / windows, 3) if pr else None,
            "n_windows": len(rr),
        }
        if pol == "spdc_residual":
            acts = [by[k][pol].get("residual_action") for k in keys if pol in by[k]]
            dist = {str(a): acts.count(a) for a in sorted({a for a in acts if a is not None})}
            probes = [by[k][pol] for k in keys if pol in by[k]
                      and by[k][pol].get("probe_mem") is not None]
            out["policies"][pol]["action_dist"] = dist
            out["policies"][pol]["probe_success"] = round(mean(
                [1.0 if r.get("probe_succ") and r["probe_succ"] > 0.5 else 0.0
                 for r in probes]), 3) if probes else None
            out["policies"][pol]["switch_rate"] = round(mean(
                [1.0 if r.get("probe_better") else 0.0 for r in probes]), 3) if probes else None
            out["policies"][pol]["cached_probes"] = sum(
                1 for r in probes if r.get("probe_cached"))

    for a, b in (("spdc_residual", BASE), ("probe_random_order", BASE),
                 ("spdc_residual", "probe_random_order")):
        if a not in pols or b not in pols:
            continue
        diffs, pairs = [], []
        for k in keys:
            if a in by[k] and b in by[k]:
                diffs.append(by[k][a]["reward"] - by[k][b]["reward"])
                pairs.append(k)
        if not diffs:
            continue
        lo, hi = boot_ci(diffs)
        by_s = {}
        for (s, _t), dv in zip(pairs, diffs):
            by_s.setdefault(s, []).append(dv)
        s_means = [mean(v) for v in by_s.values()]
        slo, shi = boot_ci(s_means)
        out["paired"][f"{a}_minus_{b}"] = {
            "delta": round(mean(diffs), 4),
            "ci95_window": [round(lo, 4), round(hi, 4)],
            "ci95_session_cluster": [round(slo, 4), round(shi, 4)],
            "n_pairs": len(diffs),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "ext", "realtime"))
    ap.add_argument("--tag", default="residual")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ext",
                                                  "rl_residual_real_summary.json"))
    ap.add_argument("--functions", nargs="*", default=FUNCS)
    a = ap.parse_args()

    result = {"meta": {"base": BASE, "bootstrap": BOOT, "tag": a.tag,
                       "note": "paired within (function, session, window); "
                               "probes/deploys are per-episode totals (last cumulative row)."},
              "functions": {}}
    pooled = {}
    print(f"{'function':24} {'policy':20} {'R':>7} {'succ':>6} {'lat':>8} "
          f"{'pr/ep':>6} {'dp/ep':>6} {'probe_r':>7}")
    for fn in a.functions:
        d = load(fn, a.outdir, a.tag)
        if d is None:
            print(f"{fn:24} (missing)")
            continue
        r = analyse(fn, d)
        result["functions"][fn] = r
        for pol in r["policies"]:
            p = r["policies"][pol]
            print(f"{fn:24} {pol:20} {p['reward']:+7.3f} {p['success']:6.3f} "
                  f"{str(p['lat_ms']):>8} {p['probes_per_ep']:6.1f} "
                  f"{p['deploys_per_ep']:6.1f} {str(p['probe_rate']):>7}")
            if pol != BASE:
                pooled.setdefault(pol, []).append(
                    r["paired"].get(f"{pol}_minus_{BASE}", {}).get("delta"))
        print()

    result["overall"] = {}
    for pol, ds in pooled.items():
        ds = [x for x in ds if x is not None]
        lo, hi = boot_ci(ds)
        result["overall"][pol] = {"mean_delta_vs_history": round(mean(ds), 4),
                                  "ci95_across_functions": [round(lo, 4), round(hi, 4)],
                                  "n_functions": len(ds)}
        print(f"overall {pol:20} vs history: {mean(ds):+.3f} "
              f"CI={[round(lo, 4), round(hi, 4)]}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("\n写盘:", a.out)


if __name__ == "__main__":
    main()
