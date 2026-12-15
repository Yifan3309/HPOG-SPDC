#!/usr/bin/env python3
"""Aggregate the real probe-budget study for the paper (no new runs).

Sources (all frozen):
    results/realtime/ow_c_<fn>_sine.json          k = 0 and k = 1 rows
    motivation_analysis/results/m1_k_sweep_dense4r.jsonl   k = 4 rows
    motivation_analysis/results/m1_combined.json  rewards, lambda*, p95
    motivation_analysis/results/m3_price.json     probe price components

Output:
    results/paper/probe_budget.json

The k = 0 and k = 1 rows are the same rows used by the main table; the k = 4
rows are the dense run of 2026-10-22 on the same three functions, sessions,
and arrival trajectories.

Usage:
    python3 code/eval/real_probe_budget.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MOT = os.path.join(ROOT, "motivation_analysis", "results")
OUT = os.path.join(ROOT, "results", "paper", "probe_budget.json")

FUNCS = {
    "xfb_text_encrypt": "encrypt",
    "fb_matmul": "matmul",
    "xfb_multimedia_resnet": "resnet",
}
BASE_POLICY = {"k0": "history_correct", "k1": "probe_random_order"}


def frozen_rows(fn, policy):
    path = os.path.join(ROOT, "results", "realtime", f"ow_c_{fn}_sine.json")
    d = json.load(open(path))
    return [r for r in d["rows"] if r["policy"] == policy]


def dense_rows(fn):
    rows = []
    for name in ("m1_k_sweep_dense4r.jsonl", "m1_k_sweep_dense4r5_missing.jsonl"):
        p = os.path.join(MOT, name)
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            if r["function"] == fn and r.get("k") == 4:
                rows.append(r)
    return rows


def summarize(rows, k, has_fail_counts=False):
    n = len(rows)
    rew = sum(r["reward"] for r in rows) / n
    succ = sum(r["success"] for r in rows) / n
    p95 = [r.get("p95_lat_ms") for r in rows if r.get("p95_lat_ms")]
    probes = sum(r.get("probes_win", 0.0) for r in rows)
    failed_windows = sum(1 for r in rows if r["success"] == 0.0)
    if has_fail_counts:
        failed_req = sum(r.get("n_fail", 0) for r in rows)
        req = sum(r.get("n_req", 0) for r in rows)
    else:
        req = sum(r.get("arrivals", 0) for r in rows)
        failed_req = sum(r.get("arrivals", 0) * (1 - r["success"]) for r in rows)
    return {
        "k": k,
        "n_windows": n,
        "reward": round(rew, 4),
        "success": round(succ, 3),
        "p95_ms": round(sum(p95) / len(p95), 1) if p95 else None,
        "probes_per_window": round(probes / n, 3) if k else 0.0,
        "fully_failed_windows": failed_windows,
        "failed_requests": int(round(failed_req)),
        "requests": int(round(req)),
    }


def main():
    m1 = json.load(open(os.path.join(MOT, "m1_combined.json")))["functions"]
    price = json.load(open(os.path.join(MOT, "m3_price.json")))

    out = {"meta": {
        "protocol": ("k=0/1 from the frozen main rows, k=4 from the dense run "
                     "(3 sessions x 8 windows, same arrivals)"),
        "functions": list(FUNCS),
        "k_grid": [0, 1, 4],
        "source_rewards": "motivation_analysis/results/m1_combined.json",
        "source_price": "motivation_analysis/results/m3_price.json",
    }, "functions": {}, "price": {}}

    for fn, short in FUNCS.items():
        rows = {
            "k0": summarize(frozen_rows(fn, BASE_POLICY["k0"]), 0),
            "k1": summarize(frozen_rows(fn, BASE_POLICY["k1"]), 1),
            "k4": summarize(dense_rows(fn), 4, has_fail_counts=True),
        }
        base = m1[fn]["k0"]["reward"]
        for key, k in (("k1", 1), ("k4", 4)):
            d = rows[key]["reward"] - base
            rows[key]["delta_vs_k0"] = round(d, 4)
            rows[key]["lambda_star"] = round(d / k, 4)
            if key in m1[fn]:
                ci = m1[fn][key].get("delta_reward_ci95_window")
                rows[key]["delta_ci95_window"] = ci
        out["functions"][short] = {"raw_name": fn, **rows}

    for fn, short in FUNCS.items():
        p = price[fn]
        out["price"][short] = {
            "n_probes": p["n_probes"],
            "probe_failure_rate": round(p["n_failed"] / p["n_probes"], 3),
            "deploy_api_p50_ms": p["deploy_p50"],
            "invoke_wall_p50_s": round(p["wall_p50"] / 1000.0, 2),
            "invoke_wall_p95_s": round(p["wall_p95"] / 1000.0, 2),
        }

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", os.path.relpath(OUT, ROOT))
    for short, v in out["functions"].items():
        for k in ("k1", "k4"):
            r = v[k]
            print(f"  {short:8s} k={r['k']} reward={r['reward']:.3f} "
                  f"d={r['delta_vs_k0']:+.3f} p95={r['p95_ms']} "
                  f"lam*={r['lambda_star']:+.4f} failedW={r['fully_failed_windows']} "
                  f"failedReq={r['failed_requests']}")
    for short, p in out["price"].items():
        print(f"  price {short:8s} deploy_p50={p['deploy_api_p50_ms']}ms "
              f"wall_p50={p['invoke_wall_p50_s']}s fail={p['probe_failure_rate']}")


if __name__ == "__main__":
    main()
