#!/usr/bin/env python3
"""Build the 5-function probe-cost averages (2-session protocol).

Dense k=4 is completed for face/sebs from
`m1_k_sweep_dense4r5_missing.jsonl`; the existing three functions are read
from `m1_k_sweep_dense4r.jsonl`.  Only sessions 0/1 are used so that the
dense point matches the 2-session residual protocol (history/residual/random).

Outputs `results/probe_cost.json`:
  - per-function means for history / residual / random / dense
  - equal-weight 5-function means and bootstrap 95% CIs over functions
"""
import glob
import json
import os

import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))

FUNCS = [
    "fb_face_detection",
    "fb_matmul",
    "sebs_110_dynamic_html",
    "xfb_multimedia_resnet",
    "xfb_text_encrypt",
]
SHORT = {
    "fb_face_detection": "face",
    "fb_matmul": "matmul",
    "sebs_110_dynamic_html": "sebs",
    "xfb_multimedia_resnet": "resnet",
    "xfb_text_encrypt": "encrypt",
}
POLICIES = {
    "history": "history_correct",
    "residual": "spdc_residual",
    "random": "probe_random_order",
}
DENSE_FILES = [
    os.path.join(MA, "results", "m1_k_sweep_dense4r.jsonl"),
    os.path.join(MA, "results", "m1_k_sweep_dense4r5_missing.jsonl"),
]
RESIDUAL_GLOB = os.path.join(ROOT, "results", "ext", "realtime",
                             "ow_residual_best500k_s1_*_sine.json")


def _boot_ci(vals, n_boot=5000, seed=0):
    vals = np.asarray(vals, dtype=float)
    if np.allclose(vals, 0):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    n = vals.size
    boot = np.array([rng.choice(vals, n, replace=True).mean()
                     for _ in range(n_boot)])
    return [round(float(np.percentile(boot, 2.5)), 4),
            round(float(np.percentile(boot, 97.5)), 4)]


def _load_residual():
    rows = {}
    meta = {}
    for fp in sorted(glob.glob(RESIDUAL_GLOB)):
        d = json.load(open(fp))
        fn = d["function"]
        if fn not in FUNCS:
            continue
        meta[fn] = d
        for r in d["rows"]:
            rows[(fn, r["policy"], r.get("session"), r["t"])] = r
    return rows, meta


def _load_dense():
    rows = {}
    for fp in DENSE_FILES:
        for line in open(fp):
            r = json.loads(line)
            if r.get("k") != 4 or r.get("session") not in (0, 1):
                continue
            if r["function"] not in FUNCS:
                continue
            rows[(r["function"], r["session"], r["t"])] = r
    return rows


def _r2(y, yhat):
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0


def _cold_model(k, A, tau):
    return A * (1.0 - np.exp(-k / tau))


def _time_model(k, c, alpha):
    return c * np.power(k, alpha)


def _inc(rows, fn, policy, s, t):
    """Per-window increments; the residual logs store cumulative counters."""
    cur = rows[(fn, policy, s, t)]
    if t == 0:
        prev = {"probe_invocations": 0, "probe_wall_s": 0.0,
                "deploy_count": 0}
    else:
        prev = rows[(fn, policy, s, t - 1)]
    return {
        "k": cur["probe_invocations"] - prev["probe_invocations"],
        "ps": cur["probe_wall_s"] - prev["probe_wall_s"],
        "dep": cur["deploy_count"] - prev["deploy_count"],
        "cold": cur["cold"] / max(cur["arrivals"], 1),
        "reward": cur["reward"],
        "n": cur["n"],
        "arrivals": cur["arrivals"],
    }


def main():
    residual, meta = _load_residual()
    dense = _load_dense()

    assert len(dense) == 80, f"expected 5 functions x 2 sessions x 8 = 80 dense windows, got {len(dense)}"
    assert len({k[0] for k in dense}) == 5

    # Validate the arrival trajectory against the residual-protocol history.
    mismatches = []
    for (fn, s, t), r in dense.items():
        h = residual[(fn, "history_correct", s, t)]
        if abs(float(r["n"]) - float(h["n"])) > 1e-6 or r["arrivals"] != h["arrivals"]:
            mismatches.append((fn, s, t, r["n"], h["n"], r["arrivals"], h["arrivals"]))
    assert not mismatches, f"trajectory mismatch: {mismatches[:3]}"

    per_fn = {}
    for fn in FUNCS:
        per_fn[fn] = {}
        for name, policy in POLICIES.items():
            vals = {"k": [], "ps": [], "dep": [], "cold": [], "reward": []}
            for s in (0, 1):
                for t in range(8):
                    x = _inc(residual, fn, policy, s, t)
                    h = residual[(fn, "history_correct", s, t)]
                    vals["k"].append(x["k"])
                    vals["ps"].append(x["ps"])
                    vals["dep"].append(x["dep"])
                    vals["cold"].append(x["cold"])
                    vals["reward"].append(x["reward"])
            per_fn[fn][name] = {
                "k": round(float(np.mean(vals["k"])), 4),
                "cold_share": round(100.0 * float(np.mean(vals["cold"])), 4),
                "dcold_pp": 0.0 if name == "history" else None,
                "probe_s_per_window": round(float(np.mean(vals["ps"])), 4),
                "deploys_per_window": round(float(np.mean(vals["dep"])), 4),
                "reward": round(float(np.mean(vals["reward"])), 4),
            }
        h_cold = per_fn[fn]["history"]["cold_share"]
        for name in ("residual", "random"):
            per_fn[fn][name]["dcold_pp"] = round(
                per_fn[fn][name]["cold_share"] - h_cold, 4)

        # Dense baseline uses the same history windows.
        vals = {"k": [], "ps": [], "dep": [], "cold": [], "reward": []}
        for s in (0, 1):
            for t in range(8):
                r = dense[(fn, s, t)]
                vals["k"].append(r["probes_win"])
                vals["ps"].append(r["probe_wall_s_win"])
                vals["dep"].append(r["deploys_win"])
                vals["cold"].append(100.0 * r["n_cold"] / max(r["n_req"], 1))
                vals["reward"].append(r["reward"])
        per_fn[fn]["dense"] = {
            "k": round(float(np.mean(vals["k"])), 4),
            "cold_share": round(float(np.mean(vals["cold"])), 4),
            "dcold_pp": round(float(np.mean(vals["cold"])) - h_cold, 4),
            "probe_s_per_window": round(float(np.mean(vals["ps"])), 4),
            "deploys_per_window": round(float(np.mean(vals["dep"])), 4),
            "reward": round(float(np.mean(vals["reward"])), 4),
        }

    policies = {}
    for name in ("history", "residual", "random", "dense"):
        k = [per_fn[fn][name]["k"] for fn in FUNCS]
        dcold = [per_fn[fn][name]["dcold_pp"] for fn in FUNCS]
        ps = [per_fn[fn][name]["probe_s_per_window"] for fn in FUNCS]
        dep = [per_fn[fn][name]["deploys_per_window"] for fn in FUNCS]
        reward = [per_fn[fn][name]["reward"] for fn in FUNCS]
        policies[name] = {
            "k_mean": round(float(np.mean(k)), 4),
            "k_per_function": [round(float(x), 4) for x in k],
            "dcold_pp_mean": round(float(np.mean(dcold)), 4),
            "dcold_pp_ci95": _boot_ci(dcold),
            "dcold_pp_per_function": [round(float(x), 4) for x in dcold],
            "probe_s_mean": round(float(np.mean(ps)), 4),
            "probe_s_ci95": _boot_ci(ps),
            "probe_s_per_function": [round(float(x), 4) for x in ps],
            "deploys_mean": round(float(np.mean(dep)), 4),
            "reward_mean": round(float(np.mean(reward)), 4),
        }

    order = ["history", "residual", "random", "dense"]
    x = np.array([policies[n]["k_mean"] for n in order], dtype=float)
    y_cold = np.array([policies[n]["dcold_pp_mean"] for n in order], dtype=float)
    y_time = np.array([policies[n]["probe_s_mean"] for n in order], dtype=float)

    cold_popt, _ = curve_fit(_cold_model, x, y_cold, p0=[16.0, 0.8],
                             bounds=([0.0, 1e-3], [100.0, 100.0]))
    time_popt, _ = curve_fit(_time_model, x, y_time, p0=[5.5, 1.0],
                             bounds=([0.0, 0.05], [100.0, 5.0]))
    fits = {
        "cold": {
            "model": "A*(1-exp(-k/tau))",
            "A": round(float(cold_popt[0]), 4),
            "tau": round(float(cold_popt[1]), 4),
            "r2": round(_r2(y_cold, _cold_model(x, *cold_popt)), 4),
            "n_points": int(x.size),
        },
        "time": {
            "model": "c*k^alpha",
            "c": round(float(time_popt[0]), 4),
            "alpha": round(float(time_popt[1]), 4),
            "r2": round(_r2(y_time, _time_model(x, *time_popt)), 4),
            "n_points": int(x.size),
        },
    }

    out = {
        "meta": {
            "protocol": "2 sessions x 8 windows, sine; history/residual/random "
                        "from ow_residual_best500k_s1; dense k=4 from "
                        "dense4r (sessions 0/1) + dense4r5_missing",
            "functions": FUNCS,
            "short_names": SHORT,
            "n_functions": len(FUNCS),
            "window_s": 5.0,
            "n_windows_per_function": 16,
            "seed": 0,
            "dense_source_files": [os.path.relpath(p, ROOT) for p in DENSE_FILES],
        },
        "policies": policies,
        "fits": fits,
        "per_function": per_fn,
    }
    out_path = os.path.join(MA, "results", "probe_cost.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print("wrote", os.path.relpath(out_path, ROOT))
    for name, p in policies.items():
        print(f"{name:8s} k={p['k_mean']:.3f} "
              f"dcold={p['dcold_pp_mean']:+.2f}pp {p['dcold_pp_ci95']} "
              f"ps={p['probe_s_mean']:.2f}s {p['probe_s_ci95']}")
    print(f"cold fit A={fits['cold']['A']} tau={fits['cold']['tau']} "
          f"R2={fits['cold']['r2']}")
    print(f"time fit c={fits['time']['c']} alpha={fits['time']['alpha']} "
          f"R2={fits['time']['r2']}")


if __name__ == "__main__":
    main()
