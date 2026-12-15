#!/usr/bin/env python3
"""Price a probe by the same GB-s tariff the reward already uses for users.

No new measurements: reads the k-sweep probe-event log
(motivation_analysis/results/m1_k_sweep_dense4r.jsonl), which records, for every
probe, the configuration, the wall time and whether it succeeded.

Why this file exists
--------------------
On a self-hosted cluster there is no per-invocation bill, so the only price the
reward can see is the sandbox residual (results/paper/threat_experiments.json,
price block). Commercial FaaS bills every invocation, and our reward already
prices *user* requests with a GB-s tariff

    cost_usd = (mem/1024) * (dur_s) * 1.66667e-5

(the AWS Lambda x86 list price). Applying the same tariff to probe events gives
the missing price directly. Because the reward normalizes cost per request and
caps the cost term at 1e-4 USD/request, the price is piecewise:

    cp   = (mem/1024) * min(mean_lat, timeout) / 1000 * P     # user, per request
    cp'  = cp + c_probe / N                                   # + one window of probes
    price = 0.25 * (min(cp'/1e-4, 1) - min(cp/1e-4, 1))  per probe (k=4 -> /4)

A window whose user cost already exceeds the cap cannot be charged for probes:
the term is flat. We report how often that happens instead of hiding it.

Output: results/paper/probe_billing.json
"""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVENTS = os.path.join(ROOT, "motivation_analysis", "results", "m1_k_sweep_dense4r.jsonl")
COMBINED = os.path.join(ROOT, "motivation_analysis", "results", "m1_combined.json")
OUT = os.path.join(ROOT, "results", "paper", "probe_billing.json")

P = 1.66667e-5          # USD per GB-s (AWS Lambda x86 list price)
CAP = 1e-4              # USD/request at which the reward's cost term saturates
W_COST = 0.25
BOOT = 2000


def boot_ci(xs, n=BOOT, seed=0):
    xs = [float(x) for x in xs]
    if len(xs) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    a = np.asarray(xs)
    m = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)])
    m.sort()
    return [float(m[int(0.025 * n)]), float(m[int(0.975 * n)])]


def probe_usd(ev, factor=1.0):
    """Billed USD for one probe: GB-s tariff on the observed wall time.

    Wall time is used (not the reported execution duration) because a cold probe
    also pays for initialization; the value is capped at the action timeout.
    """
    dur_s = min(float(ev["wall_ms"]), float(ev["timeout_s"]) * 1000.0) / 1000.0
    return factor * (float(ev["mem"]) / 1024.0) * dur_s * P


def load_windows():
    by = {}
    for ln in open(EVENTS):
        r = json.loads(ln)
        by.setdefault((r["function"], r["k"], r["session"]), []).append(r)
    return by


def price_windows(rows, factor=1.0):
    """Price per probe for each window; returns (prices, n_saturated, bills)."""
    out, sat, bills = [], 0, []
    for r in rows:
        n = max(int(r["n_req"]), 1)
        mem = float(r["mem"])
        lat = float(r["mean_lat_ms"]) if r["mean_lat_ms"] is not None else float(r["timeout_s"]) * 1000.0
        cp = (mem / 1024.0) * (min(lat, float(r["timeout_s"]) * 1000.0) / 1000.0) * P
        c = sum(probe_usd(e, factor) for e in r["probe_events"])
        before = W_COST * (1.0 - min(cp / CAP, 1.0))
        after = W_COST * (1.0 - min((cp + c / n) / CAP, 1.0))
        k = max(int(r["probes_win"]), 1)
        out.append((before - after) / k)
        bills.append(c)
        if cp >= CAP:
            sat += 1
    return out, sat, bills


def kstar(r0, r1, r4, lam):
    vals = {0: r0, 1: r1 - lam, 4: r4 - 4 * lam}
    return max(vals, key=vals.get)


def main():
    comb = json.load(open(COMBINED))["functions"]
    windows = load_windows()
    res = {"meta": {
        "tariff_usd_per_gb_s": P, "cost_cap_usd_per_req": CAP,
        "cost_weight": W_COST, "bootstrap": BOOT,
        "note": "offline derivation, no new runs; probe bill = GB-s tariff on the "
                "probe's wall time, capped at the action timeout; user cost per "
                "request uses the window mean latency",
        "source": "motivation_analysis/results/m1_k_sweep_dense4r.jsonl",
    }, "per_function": {}, "sensitivity_10x": {}}

    print(f"{'function':24} {'lambda_bill':>11} {'CI':>20} {'sat.':>6} "
          f"{'k*@bill':>8} {'argmax':>7} {'x10':>8}")
    for fn, v in comb.items():
        rows = [r for (f, k, s), rr in windows.items() if f == fn for r in rr]
        lam, sat, bills = price_windows(rows)
        lam10, _, _ = price_windows(rows, factor=10.0)
        m, m10 = float(np.mean(lam)), float(np.mean(lam10))
        r0, r1, r4 = v["k0"]["reward"], v["k1"]["reward"], v["k4"]["reward"]
        arg = max({0: r0, 1: r1, 4: r4}, key=lambda k: {0: r0, 1: r1, 4: r4}[k])
        res["per_function"][fn] = {
            "lambda_bill": round(m, 6),
            "ci95_window": [round(x, 6) for x in boot_ci(lam)],
            "saturated_windows": sat,
            "n_windows": len(rows),
            "mean_probe_usd": round(float(np.mean(bills)), 8),
            "kstar_at_bill": kstar(r0, r1, r4, m),
            "argmax_k": arg,
            "rewards": {"k0": r0, "k1": r1, "k4": r4},
        }
        res["sensitivity_10x"][fn] = {
            "lambda_bill": round(m10, 6),
            "kstar_at_bill": kstar(r0, r1, r4, m10),
        }
        print(f"{fn:24} {m:11.5f} {str([round(x,5) for x in boot_ci(lam)]):>20} "
              f"{sat:3}/{len(rows):<2} {kstar(r0, r1, r4, m):8d} {arg:7d} {m10:8.5f}")

    js = [v["lambda_bill"] for v in res["per_function"].values()]
    res["overall"] = {
        "mean_lambda_bill": round(float(np.mean(js)), 6),
        "ci95_across_functions": [round(x, 6) for x in boot_ci(js)],
        "agree_kstar_with_argmax": sum(
            v["kstar_at_bill"] == v["argmax_k"] for v in res["per_function"].values()),
        "n_functions": len(js),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    o = res["overall"]
    print(f"\nmean lambda_bill = {o['mean_lambda_bill']:.5f} "
          f"CI={o['ci95_across_functions']}; "
          f"k* agrees with argmax on {o['agree_kstar_with_argmax']}/{o['n_functions']}")
    print("写盘:", OUT)


if __name__ == "__main__":
    main()
