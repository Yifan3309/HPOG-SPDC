#!/usr/bin/env python3
"""Combine frozen k=0/1 (main real run) with the new dense k=4 sweep.

Pairing is by (function, session, window); the frozen run used seed=session and
so does scripts/m1_k_sweep.py, so the arrival trajectory should match.  We
assert n/arrivals match and report any mismatch.

Outputs: results/m1_combined.json
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

from faasenv.profiles import load_profiles  # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402

W = {"latency": 0.35, "cost": 0.25, "sla": 0.10, "availability": 0.30}
PROFILES = {p["name"]: FunctionProfile(p) for p in load_profiles()}
DENSE = os.path.join(MA, "results", "m1_k_sweep_dense4r.jsonl")
OUT = os.path.join(MA, "results", "m1_combined.json")


def lat_ref(fn):
    fp = PROFILES[fn]
    sm = ServiceModel({fn: fp})
    ref = SimpleNamespace(core=4, mem_mb=512, timeout_s=900)
    return max(3000.0, 2.5 * sm.service_ms(fp, ref, fp.n_hi))


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, x.size, replace=True).mean() for _ in range(B)]
    return [round(float(np.percentile(means, 2.5)), 6),
            round(float(np.percentile(means, 97.5)), 6)]


def cluster_ci(x, sessions, B=2000, seed=0):
    x = np.asarray(x, dtype=float)
    sessions = np.asarray(sessions)
    vals = np.array([x[sessions == s].mean() for s in sorted(set(sessions))])
    if vals.size < 2:
        return None
    rng = np.random.default_rng(seed)
    means = [rng.choice(vals, vals.size, replace=True).mean() for _ in range(B)]
    return [round(float(np.percentile(means, 2.5)), 6),
            round(float(np.percentile(means, 97.5)), 6)]


def L(lat, succ, lr):
    if not lat or succ <= 0:
        return 0.0
    return 1.0 - min(float(lat) / lr, 1.0)


def frozen_rows(fn):
    p = os.path.join(ROOT, "results", "realtime", f"ow_c_{fn}_sine.json")
    d = json.load(open(p))
    rows = d["rows"]
    win = int(d.get("windows", 8))
    npol = len({r["policy"] for r in rows})
    out = {}
    for i, r in enumerate(rows):
        # some older files (fb_matmul) predate the session field; rows are
        # written in session blocks of windows * n_policies.
        sess = r.get("session")
        if sess is None:
            sess = i // max(win * npol, 1)
        out[(sess, r["t"], r["policy"])] = r
    return out


def main():
    if not os.path.exists(DENSE):
        raise SystemExit(f"missing {DENSE}; run scripts/m1_k_sweep.py --ks 4 first")
    dense = [json.loads(x) for x in open(DENSE) if x.strip()]
    dense = [r for r in dense if r["k"] == 4]
    dmap = {(r["function"], r["session"], r["t"]): r for r in dense}

    out = {"functions": {}, "summary": {}}
    for fn in ("xfb_text_encrypt", "fb_matmul", "xfb_multimedia_resnet"):
        fr = frozen_rows(fn)
        lr = lat_ref(fn)
        pairs = []
        for r in dense:
            if r["function"] != fn:
                continue
            key0 = (r["session"], r["t"], "history_correct")
            key1 = (r["session"], r["t"], "probe_random_order")
            if key0 not in fr or key1 not in fr:
                continue
            h, p1 = fr[key0], fr[key1]
            match = (abs(h["n"] - r["n"]) < 1e-6 and h["arrivals"] == r["arrivals"])
            L0 = L(h["mean_lat_ms"], h["success"], lr)
            L1 = L(p1["mean_lat_ms"], p1["success"], lr)
            L4 = L(r["mean_lat_ms"], r["success"], lr)
            pairs.append({
                "session": r["session"], "t": r["t"], "trajectory_match": bool(match),
                "n": r["n"], "arrivals": r["arrivals"],
                "R0": h["reward"], "R1": p1["reward"], "R4": r["reward"],
                "succ0": h["success"], "succ1": p1["success"], "succ4": r["success"],
                "lat0": h["mean_lat_ms"], "lat1": p1["mean_lat_ms"], "lat4": r["mean_lat_ms"],
                "all_failed": bool(r["success"] <= 0),
                "p95_4": r["p95_lat_ms"],
                "dA_4": W["availability"] * (r["success"] - h["success"]),
                "dL_4": W["latency"] * (L4 - L0),
                "res_4": (r["reward"] - h["reward"]
                          - W["availability"] * (r["success"] - h["success"])
                          - W["latency"] * (L4 - L0)),
                "probes4": r["probes_win"],
            })

        if not pairs:
            continue
        sess = np.array([p["session"] for p in pairs])
        d1 = np.array([p["R1"] - p["R0"] for p in pairs], dtype=float)
        d4 = np.array([p["R4"] - p["R0"] for p in pairs], dtype=float)
        ds1 = np.array([p["succ1"] - p["succ0"] for p in pairs], dtype=float)
        ds4 = np.array([p["succ4"] - p["succ0"] for p in pairs], dtype=float)
        def arr(k):
            return np.array([p[k] for p in pairs if p[k] is not None], dtype=float)
        def mean_or_none(k):
            a = arr(k)
            return round(float(a.mean()), 1) if a.size else None
        rec = {
            "lat_ref_ms": round(lr, 1),
            "n_windows": len(pairs),
            "trajectory_match": bool(np.mean(arr("trajectory_match"))),
            "k0": {"reward": round(float(arr("R0").mean()), 6),
                   "success": round(float(arr("succ0").mean()), 6),
                   "lat_ms": mean_or_none("lat0")},
            "k1": {"reward": round(float(arr("R1").mean()), 6),
                   "success": round(float(arr("succ1").mean()), 6),
                   "lat_ms": mean_or_none("lat1"),
                   "delta_reward": round(float(d1.mean()), 6),
                   "delta_reward_ci95_window": boot_ci(d1),
                   "delta_reward_ci95_session": cluster_ci(d1, sess),
                   "delta_success": round(float(ds1.mean()), 4),
                   "delta_success_ci95_window": boot_ci(ds1),
                   "probes_per_window": 1.0,
                   "break_even_price": round(float(d1.mean()) / 1.0, 6)},
            "k4": {"reward": round(float(arr("R4").mean()), 6),
                   "success": round(float(arr("succ4").mean()), 6),
                   "lat_ms": mean_or_none("lat4"),
                   "p95_ms": mean_or_none("p95_4"),
                   "all_failed_windows": int(sum(1 for p in pairs if p["all_failed"])),
                   "delta_reward": round(float(d4.mean()), 6),
                   "delta_reward_ci95_window": boot_ci(d4),
                   "delta_reward_ci95_session": cluster_ci(d4, sess),
                   "contrib_availability": round(float(arr("dA_4").mean()), 6),
                   "contrib_latency": round(float(arr("dL_4").mean()), 6),
                   "residual_cost_sla": round(float(arr("res_4").mean()), 6),
                   "delta_success": round(float(ds4.mean()), 4),
                   "delta_success_ci95_window": boot_ci(ds4),
                   "probes_per_window": round(float(arr("probes4").mean()), 4),
                   "break_even_price": round(float(d4.mean()) / max(float(arr("probes4").mean()), 1e-9), 6)},
            "pairs": pairs,
        }
        out["functions"][fn] = rec

    # summary: sign of dense vs baseline, and whether dense is safer than k=1
    s = {}
    for fn, r in out["functions"].items():
        s[fn] = {
            "dense_delta_reward": r["k4"]["delta_reward"],
            "dense_delta_success_vs_k1": round(r["k4"]["success"] - r["k1"]["success"], 4),
            "dense_p95_ms": r["k4"]["p95_ms"],
            "k1_delta_reward": r["k1"]["delta_reward"],
        }
    out["summary"] = s
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)

    print(f"{'function':28s} {'R0':>7s} {'R1':>7s} {'R4':>7s} "
          f"{'dR4':>7s} {'succ0':>6s} {'succ1':>6s} {'succ4':>6s} {'p95_4':>7s}")
    for fn, r in out["functions"].items():
        print(f"{fn:28s} {r['k0']['reward']:7.3f} {r['k1']['reward']:7.3f} "
              f"{r['k4']['reward']:7.3f} {r['k4']['delta_reward']:+7.3f} "
              f"{r['k0']['success']:6.2f} {r['k1']['success']:6.2f} "
              f"{r['k4']['success']:6.2f} {r['k4']['p95_ms']:7.0f}")
    print("trajectory match:", {fn: r["trajectory_match"] for fn, r in out["functions"].items()})
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
