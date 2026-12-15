#!/usr/bin/env python3
"""Reproduce the phenomenon-audit tables from frozen + dense k=4 logs.

Reads:
  results/realtime/ow_c_*_sine.json          (k=0/1, frozen main run)
  results/m1_k_sweep_dense4r.jsonl           (k=4, real dense sweep)
Writes:
  results/phenomenon_audit.json
Prints:
  markdown tables for notes/phenomenon_audit.md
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

FNS = ["xfb_text_encrypt", "fb_matmul", "xfb_multimedia_resnet"]
PROFILES = {p["name"]: FunctionProfile(p) for p in load_profiles()}
DENSE = os.path.join(MA, "results", "m1_k_sweep_dense4r.jsonl")
OUT = os.path.join(MA, "results", "phenomenon_audit.json")


def q(v, p):
    v = [x for x in v if x is not None]
    return round(float(np.percentile(v, p)), 1) if v else None


def load_windows():
    """One record per (function, k, session, window)."""
    out = []
    for fn in FNS:
        d = json.load(open(os.path.join(ROOT, "results", "realtime",
                                        f"ow_c_{fn}_sine.json")))
        win = int(d.get("windows", 8))
        npol = len({r["policy"] for r in d["rows"]})
        last = {}
        for i, r in enumerate(d["rows"]):
            if r["policy"] not in ("history_correct", "probe_random_order"):
                continue
            k = 0 if r["policy"] == "history_correct" else 1
            sess = r.get("session")
            if sess is None:
                sess = i // max(win * npol, 1)
            cum = r.get("deploy_count", 0)
            key = (r["policy"], sess)
            dep = cum - last.get(key, 0)
            last[key] = cum
            out.append({
                "fn": fn, "k": k, "session": sess, "t": r["t"],
                "deploys": dep, "probes": k,
                "cold": r.get("cold", 0), "arrivals": r.get("arrivals", 0),
                "success": r.get("success", 1.0), "mem": r.get("mem"),
                "n_fail": None,
                "probe_events": [],
            })
    for line in open(DENSE):
        r = json.loads(line)
        out.append({
            "fn": r["function"], "k": 4, "session": r["session"], "t": r["t"],
            "deploys": r["deploys_win"], "probes": r["probes_win"],
            "cold": r["n_cold"], "arrivals": r["arrivals"],
            "success": r["success"], "n_fail": r["n_fail"], "mem": r["mem"],
            "probe_events": r.get("probe_events", []),
        })
    return out


def main():
    rows = load_windows()

    cold = {}
    for fn in FNS:
        cold[fn] = {}
        for k in (0, 1, 4):
            qq = [r for r in rows if r["fn"] == fn and r["k"] == k]
            qt = [r for r in qq if r["t"] > 0]
            cold[fn][k] = {
                "windows": len(qq),
                "deploys_per_window": round(float(np.mean([r["deploys"] for r in qq])), 2),
                "probes_per_window": round(float(np.mean([r["probes"] for r in qq])), 2),
                "cold_share_all": round(100 * sum(r["cold"] for r in qq)
                                        / max(sum(r["arrivals"] for r in qq), 1), 1),
                "cold_share_t_pos": round(100 * sum(r["cold"] for r in qt)
                                          / max(sum(r["arrivals"] for r in qt), 1), 1),
            }

    buckets = []
    for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 5)]:
        qq = [r for r in rows if r["t"] > 0 and lo <= r["deploys"] <= hi]
        if qq:
            buckets.append({
                "deploys_lo": lo, "deploys_hi": hi, "windows": len(qq),
                "cold_share": round(100 * sum(r["cold"] for r in qq)
                                    / max(sum(r["arrivals"] for r in qq), 1), 1),
            })

    probes = {}
    for fn in FNS:
        ev = [e for r in rows if r["fn"] == fn for e in r["probe_events"]]
        ok = [e for e in ev if e["ok"]]
        probes[fn] = {
            "attempts": len(ev),
            "failure_rate": round(1 - len(ok) / max(len(ev), 1), 3),
            "cold_rate_among_success": round(
                sum(1 for e in ok if e["cold"]) / max(len(ok), 1), 3),
            "wall_p50_all": q([e["wall_ms"] for e in ev], 50),
            "wall_p95_all": q([e["wall_ms"] for e in ev], 95),
            "wall_p50_ok": q([e["wall_ms"] for e in ok], 50),
            "wall_p95_ok": q([e["wall_ms"] for e in ok], 95),
            "deploy_p50": q([e["deploy_ms"] for e in ev], 50),
            "deploy_p95": q([e["deploy_ms"] for e in ev], 95),
        }

    failures = {}
    for fn in FNS:
        failures[fn] = {}
        for k in (0, 1, 4):
            qq = [r for r in rows if r["fn"] == fn and r["k"] == k]
            full = [r for r in qq if r["success"] <= 0]
            partial = [r for r in qq if 0 < r["success"] < 1]
            fails = sum((r["n_fail"] if r["n_fail"] is not None
                         else round((1 - r["success"]) * r["arrivals"])) for r in qq)
            failures[fn][k] = {
                "full_windows": len(full),
                "partial_windows": len(partial),
                "failed_requests": int(fails),
                "full_window_mems": sorted({r["mem"] for r in full if r["mem"] is not None}),
            }
        # failed probe memory signature
        ev = [e for r in rows if r["fn"] == fn for e in r["probe_events"] if not e["ok"]]
        if ev:
            mems = sorted({e["mem"] for e in ev})
            rss = [round(PROFILES[fn].rss_mb(e["n"]), 1) for e in ev]
            failures[fn]["failed_probes"] = {
                "n": len(ev), "mems": mems,
                "predicted_rss_mb_min_max": [min(rss), max(rss)],
                "all_mem_below_rss": bool(all(e["mem"] < PROFILES[fn].rss_mb(e["n"])
                                              for e in ev)),
            }

    out = {"cold_share": cold, "deploy_buckets": buckets,
           "probes": probes, "failures": failures}
    json.dump(out, open(OUT, "w"), indent=1)

    print("## cold share (t>0)")
    print("| function | k | deploys/w | probes/w | cold share |")
    print("|---|---:|---:|---:|---:|")
    for fn in FNS:
        for k in (0, 1, 4):
            d = cold[fn][k]
            print(f"| {fn} | {k} | {d['deploys_per_window']:.2f} | "
                  f"{d['probes_per_window']:.2f} | {d['cold_share_t_pos']:.1f}% |")
    print("\n## deploy buckets (t>0)")
    print("| deploys/w | windows | cold share |")
    print("|---|---:|---:|")
    for b in buckets:
        print(f"| {b['deploys_lo']}–{b['deploys_hi']} | {b['windows']} | {b['cold_share']:.1f}% |")
    print("\n## probe behavior")
    print("| function | attempts | fail | cold|success | wall p50/p95 (s) | deploy p50 (ms) |")
    print("|---|---:|---:|---:|---:|---:|")
    for fn in FNS:
        p = probes[fn]
        print(f"| {fn} | {p['attempts']} | {p['failure_rate']*100:.0f}% | "
              f"{p['cold_rate_among_success']*100:.0f}% | "
              f"{p['wall_p50_all']/1000:.2f}/{p['wall_p95_all']/1000:.2f} | "
              f"{p['deploy_p50']:.0f} |")
    print("\n## failures")
    for fn in FNS:
        print(fn, json.dumps(failures[fn]))
    print("\nwrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
