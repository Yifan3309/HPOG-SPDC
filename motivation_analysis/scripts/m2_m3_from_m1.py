#!/usr/bin/env python3
"""M2/M3 from the M1 dense sweep (no new runs).

M2: failure anatomy — which windows fail, at which memory, and is mem below
    the calibrated RSS (OOM signature)?
M3: probe price — deploy API time, probe invoke wall/latency, total per probe;
    p50/p95 per function.

Outputs: results/m2_failures.json, results/m3_price.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

from faasenv.profiles import load_profiles  # noqa: E402
from faasenv.service_model import FunctionProfile  # noqa: E402

PROFILES = {p["name"]: FunctionProfile(p) for p in load_profiles()}
IN = os.path.join(MA, "results", "m1_k_sweep_dense4r.jsonl")


def q(v, p):
    v = [x for x in v if x is not None]
    return round(float(np.percentile(v, p)), 2) if v else None


def main():
    rows = [json.loads(x) for x in open(IN) if x.strip()]
    fails, probes = [], []
    for r in rows:
        if r["n_fail"] > 0:
            fp = PROFILES[r["function"]]
            rss = fp.rss_mb(r["n"])
            fails.append({
                "function": r["function"], "k": r["k"], "session": r["session"],
                "t": r["t"], "n": round(r["n"], 1), "mem": r["mem"],
                "timeout_s": r["timeout_s"], "n_req": r["n_req"],
                "n_fail": r["n_fail"], "success": r["success"],
                "mean_lat_ms": r["mean_lat_ms"],
                "predicted_rss_mb": round(rss, 1),
                "mem_below_rss": bool(r["mem"] < rss),
            })
        for e in r.get("probe_events", []):
            probes.append({
                "function": r["function"], "k": r["k"],
                "ok": e["ok"], "mem": e["mem"],
                "probe_lat_ms": e["probe_lat_ms"],
                "wall_ms": e["wall_ms"], "deploy_ms": e["deploy_ms"],
                "total_ms": (e["wall_ms"] + e["deploy_ms"]),
            })

    m2 = {}
    for f in fails:
        key = f["function"]
        d = m2.setdefault(key, {"failed_windows": 0, "failed_requests": 0,
                                "min_mem_on_failure": None, "max_mem_on_failure": None,
                                "all_below_rss": True, "examples": []})
        d["failed_windows"] += 1
        d["failed_requests"] += f["n_fail"]
        d["min_mem_on_failure"] = (f["mem"] if d["min_mem_on_failure"] is None
                                   else min(d["min_mem_on_failure"], f["mem"]))
        d["max_mem_on_failure"] = (f["mem"] if d["max_mem_on_failure"] is None
                                   else max(d["max_mem_on_failure"], f["mem"]))
        d["all_below_rss"] = d["all_below_rss"] and f["mem_below_rss"]
        if len(d["examples"]) < 5:
            d["examples"].append(f)
    # windows with no failure are not listed; add total windows per function/k
    totals = {}
    for r in rows:
        key = (r["function"], r["k"])
        t = totals.setdefault(key, {"windows": 0, "failed_windows": 0})
        t["windows"] += 1
        t["failed_windows"] += int(r["n_fail"] > 0)
    m2["totals"] = {f"{fn}|k={k}": v for (fn, k), v in sorted(totals.items())}

    m3 = {}
    for p in probes:
        d = m3.setdefault(p["function"], {
            "n_probes": 0, "n_failed": 0,
            "deploy_ms": [], "wall_ms": [], "probe_lat_ms": [], "total_ms": [],
        })
        d["n_probes"] += 1
        d["n_failed"] += int(not p["ok"])
        d["deploy_ms"].append(p["deploy_ms"])
        d["wall_ms"].append(p["wall_ms"])
        d["probe_lat_ms"].append(p["probe_lat_ms"])
        d["total_ms"].append(p["total_ms"])
    for fn, d in m3.items():
        d["deploy_p50"] = q(d["deploy_ms"], 50)
        d["deploy_p95"] = q(d["deploy_ms"], 95)
        d["wall_p50"] = q(d["wall_ms"], 50)
        d["wall_p95"] = q(d["wall_ms"], 95)
        d["probe_lat_p50"] = q(d["probe_lat_ms"], 50)
        d["total_p50"] = q(d["total_ms"], 50)
        d["total_p95"] = q(d["total_ms"], 95)
        d["total_s_p50"] = round(d["total_p50"] / 1000.0, 3) if d["total_p50"] else None
        d["lambda_time_upper_p50"] = (round(d["total_p50"] / 5000.0, 3)
                                      if d["total_p50"] else None)
        for k in ("deploy_ms", "wall_ms", "probe_lat_ms", "total_ms"):
            d.pop(k)

    os.makedirs(os.path.join(MA, "results"), exist_ok=True)
    json.dump({"failures": fails, "summary": m2},
              open(os.path.join(MA, "results", "m2_failures.json"), "w"), indent=1)
    json.dump(m3, open(os.path.join(MA, "results", "m3_price.json"), "w"), indent=1)

    print("== M2 failures ==")
    for fn, d in m2.items():
        if fn == "totals":
            continue
        print(f"  {fn}: windows={d['failed_windows']} reqs={d['failed_requests']} "
              f"mem={d['min_mem_on_failure']}-{d['max_mem_on_failure']} "
              f"all_below_rss={d['all_below_rss']}")
    print("== M3 probe price (ms) ==")
    for fn, d in m3.items():
        print(f"  {fn}: n={d['n_probes']} fail={d['n_failed']} "
              f"deploy p50/p95={d['deploy_p50']}/{d['deploy_p95']} "
              f"invoke p50/p95={d['wall_p50']}/{d['wall_p95']} "
              f"total p50={d['total_p50']} (~{d['total_s_p50']}s, "
              f"lambda_time={d['lambda_time_upper_p50']})")
    print("wrote results/m2_failures.json, results/m3_price.json")


if __name__ == "__main__":
    main()
