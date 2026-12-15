#!/usr/bin/env python3
"""Aggregate the 2026-10-27 threat-closing runs (no new measurements).

Inputs (all written by motivation_analysis/scripts/run_threat_experiments.sh):
  results/ext/realtime/shadow/ow_c_shadow_k1_<fn>_sine.json   # #2 probe price (k=1, paired)
  results/ext/realtime_k3/ow_residual_best500k_s1_<fn>_sine.json  # #1 held-out session 2
  results/ext/realtime/bo_pair/ow_c_bo_pair_<fn>_sine.json    # #3 BO k=1 vs k=4

Output: results/paper/threat_experiments.json

Three questions:
  price       : 同一决策下多探测 1 次/窗的代价（reward 单位）＝ λ 的实测值
  residual_s2 : 残差 PPO 在未参与选点的第三个 session 上是否仍优于 history
  bo_budget   : BO 的劣势是否只是"预算太小"（k=1 vs k=4，同会话配对）
"""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "paper", "threat_experiments.json")
FUNCS = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
         "xfb_text_encrypt", "xfb_multimedia_resnet"]
BOOT = 2000


def boot_ci(xs, n=BOOT, seed=0):
    xs = [float(x) for x in xs]
    if len(xs) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    a = np.asarray(xs)
    means = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)])
    means.sort()
    return [float(means[int(0.025 * n)]), float(means[int(0.975 * n)])]


def mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def load(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def index(rows):
    """(session, t) -> {policy: row}; 缺 session 时按行序推断。"""
    by, n_pol = {}, {}
    for r in rows:
        n_pol.setdefault(r["policy"], 0)
    block = None
    for i, r in enumerate(rows):
        n_pol[r["policy"]] += 1
    if rows and "session" not in rows[0]:
        pols = len({r["policy"] for r in rows})
        block = None
        windows = max(r["t"] for r in rows) + 1
        for i, r in enumerate(rows):
            r["session"] = i // (windows * pols)
    for r in rows:
        by.setdefault((r.get("session", 0), r["t"]), {})[r["policy"]] = r
    return by


def per_episode(by, windows):
    """episode 级 probes/deploys（row 里是累计值，取每 session 最后一个窗口）。"""
    ep = {}
    for (s, t), m in by.items():
        for pol, r in m.items():
            if t == windows - 1:
                ep[(s, pol)] = (int(r.get("probe_invocations", 0)),
                                int(r.get("deploy_count", 0)))
    return ep


def paired(by, pol, base):
    ds, extra = [], {"d_succ": [], "d_lat": [], "d_cold": []}
    for k in sorted(by):
        m = by[k]
        if pol in m and base in m:
            a, b = m[pol], m[base]
            ds.append(a["reward"] - b["reward"])
            extra["d_succ"].append(a["success"] - b["success"])
            la, lb = a.get("mean_lat_ms"), b.get("mean_lat_ms")
            if la is not None and lb is not None:
                extra["d_lat"].append(la - lb)
            extra["d_cold"].append(a.get("cold", 0) - b.get("cold", 0))
    out = {"delta": mean(ds), "ci95_window": boot_ci(ds), "n_pairs": len(ds)}
    for k, v in extra.items():
        out[k] = mean(v)
    return out


# ---------------------------------------------------------------- #2 price
def price():
    res = {"per_function": {}, "skipped": []}
    for fn in FUNCS:
        d = load(os.path.join(ROOT, "results/ext/realtime/shadow",
                              f"ow_c_shadow_k1_{fn}_sine.json"))
        if d is None:
            res["skipped"].append(fn)
            continue
        by = index(d["rows"])
        ep = per_episode(by, d["windows"])
        pp = paired(by, "history_shadow", "history_correct")
        n_win = pp["n_pairs"]
        # 决策未变的子集：探针会改变观测 → 修正状态 → 配置选择可能漂移，
        # 价格只应在"同一决策"上取，否则会把决策差异算进价格。
        keys = [k for k in sorted(by)
                if {"history_shadow", "history_correct"} <= set(by[k])]
        same = [k for k in keys
                if (by[k]["history_correct"]["mem"], by[k]["history_correct"]["timeout"])
                == (by[k]["history_shadow"]["mem"], by[k]["history_shadow"]["timeout"])]
        dm = [by[k]["history_shadow"]["reward"] - by[k]["history_correct"]["reward"]
              for k in same]
        probes = [ep[(s, "history_shadow")][0] for (s, p) in ep if p == "history_shadow"]
        wall = []
        for r in d["rows"]:
            if r["policy"] == "history_shadow" and r["t"] == d["windows"] - 1:
                wall.append(r.get("probe_wall_s", 0.0))
        res["per_function"][fn] = {
            "d_reward": round(pp["delta"], 5),
            "ci95_window": [round(x, 5) for x in pp["ci95_window"]],
            "d_success": round(pp["d_succ"], 4),
            "d_lat_ms": round(pp["d_lat"], 1),
            "d_cold": round(pp["d_cold"], 3),
            "probes_per_window": round(mean(probes) / d["windows"], 3),
            "probe_wall_s_per_window": round(mean(wall) / d["windows"], 3),
            "n_pairs": n_win,
            "matched_windows": len(same),
            "d_reward_matched": round(mean(dm), 5),
            "ci95_matched": [round(x, 5) for x in boot_ci(dm)],
        }
    ds = [v["d_reward_matched"] for v in res["per_function"].values()]
    da = [v["d_reward"] for v in res["per_function"].values()]
    if ds:
        res["overall"] = {
            "mean_d_reward": round(mean(da), 5),
            "mean_d_reward_matched": round(mean(ds), 5),
            "ci95_across_functions_matched": [round(x, 5) for x in boot_ci(ds)],
            "lambda_measured": round(-mean(ds), 5),
            "matched_windows": sum(v["matched_windows"] for v in
                                   res["per_function"].values()),
            "n_windows": sum(v["n_pairs"] for v in res["per_function"].values()),
            "n_functions": len(ds),
        }
    return res


# ------------------------------------------------------------- #1 residual
def residual():
    res = {"per_function": {}, "skipped": []}
    for fn in FUNCS:
        d = load(os.path.join(ROOT, "results/ext/realtime_k3",
                              f"ow_residual_best500k_s1_{fn}_sine.json"))
        if d is None:
            res["skipped"].append(fn)
            continue
        by = index(d["rows"])
        sessions = sorted({s for s, _ in by})
        per_s = {}
        for s in sessions:
            sub = {(ss, t): m for (ss, t), m in by.items() if ss == s}
            p = paired(sub, "spdc_residual", "history_correct")
            pr = paired(sub, "probe_random_order", "history_correct")
            per_s[str(s)] = {
                "residual_delta": round(p["delta"], 5),
                "residual_ci95": [round(x, 5) for x in p["ci95_window"]],
                "probe_delta": round(pr["delta"], 5),
                "n_pairs": p["n_pairs"],
            }
        if "2" in per_s:
            res["per_function"][fn] = per_s
    if res["per_function"]:
        s2 = [v["2"]["residual_delta"] for v in res["per_function"].values()]
        s12 = []
        for v in res["per_function"].values():
            s12.extend([v.get("0", {}).get("residual_delta", np.nan),
                        v.get("1", {}).get("residual_delta", np.nan)])
        s12 = [x for x in s12 if not np.isnan(x)]
        res["overall"] = {
            "mean_delta_session2": round(mean(s2), 5),
            "ci95_across_functions_session2": [round(x, 5) for x in boot_ci(s2)],
            "mean_delta_sessions01": round(mean(s12), 5),
            "n_functions": len(s2),
        }
    return res


# ------------------------------------------------------------- #3 BO budget
def bo_budget():
    res = {"per_function": {}, "skipped": []}
    for fn in FUNCS:
        d = load(os.path.join(ROOT, "results/ext/realtime/bo_pair",
                              f"ow_c_bo_pair_{fn}_sine.json"))
        if d is None:
            res["skipped"].append(fn)
            continue
        by = index(d["rows"])
        ep = per_episode(by, d["windows"])
        p = paired(by, "bo_online4", "bo_online")
        n = len([k for k in by if "bo_online" in by[k] and "bo_online4" in by[k]])
        res["per_function"][fn] = {
            "bo_k1": round(mean([by[k]["bo_online"]["reward"] for k in by
                                 if "bo_online" in by[k]]), 5),
            "bo_k4": round(mean([by[k]["bo_online4"]["reward"] for k in by
                                 if "bo_online4" in by[k]]), 5),
            "delta_k4_k1": round(p["delta"], 5),
            "ci95_window": [round(x, 5) for x in p["ci95_window"]],
            "d_success": round(p["d_succ"], 4),
            "probes_per_window_k1": round(mean([ep[(s, "bo_online")][0] for (s, pol) in ep
                                               if pol == "bo_online"]) / d["windows"], 3),
            "probes_per_window_k4": round(mean([ep[(s, "bo_online4")][0] for (s, pol) in ep
                                                if pol == "bo_online4"]) / d["windows"], 3),
            "deploys_per_window_k1": round(mean([ep[(s, "bo_online")][1] for (s, pol) in ep
                                                 if pol == "bo_online"]) / d["windows"], 2),
            "deploys_per_window_k4": round(mean([ep[(s, "bo_online4")][1] for (s, pol) in ep
                                                 if pol == "bo_online4"]) / d["windows"], 2),
            "probe_wall_median_s_k4": round(float(np.median(
                [r["probe_wall_s"] for r in d["rows"]
                 if r["policy"] == "bo_online4" and r.get("probe_wall_s") is not None])), 1),
            "n_pairs": n,
        }
    if res["per_function"]:
        ds = [v["delta_k4_k1"] for v in res["per_function"].values()]
        res["overall"] = {
            "mean_delta_k4_k1": round(mean(ds), 5),
            "ci95_across_functions": [round(x, 5) for x in boot_ci(ds)],
            "n_functions": len(ds),
        }
    return res


def main():
    out = {
        "meta": {
            "date": "2026-10-27",
            "bootstrap": BOOT,
            "runtime_image": "sc-ow-python-np:nightly (numpy 1.26.4, cv2 4.10.0, "
                             "onnxruntime 1.19.2) retagged as "
                             "openwhisk/action-python-v3.11:nightly",
            "note": "paired within (function, session, window); CI = bootstrap over "
                    "windows (per function) and over functions (overall)",
            "source": "results/ext/realtime/shadow, results/ext/realtime_k3, "
                      "results/ext/realtime/bo_pair",
        },
        "price": price(),
        "residual_s2": residual(),
        "bo_budget": bo_budget(),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)

    print("== #2 probe price (delta reward, same decisions, +1 probe/window) ==")
    for fn, v in out["price"]["per_function"].items():
        print(f"  {fn:24} all={v['d_reward']:+.3f} "
              f"matched={v['d_reward_matched']:+.3f} "
              f"({v['matched_windows']}/{v['n_pairs']}) "
              f"CI={v['ci95_matched']} wall/win={v['probe_wall_s_per_window']:.2f}s")
    if "overall" in out["price"]:
        o = out["price"]["overall"]
        print(f"  {'MEAN (matched)':24} {o['mean_d_reward_matched']:+.3f} "
              f"CI={o['ci95_across_functions_matched']} "
              f"windows={o['matched_windows']}/{o['n_windows']}")

    print("\n== #1 residual: held-out session 2 ==")
    for fn, v in out["residual_s2"]["per_function"].items():
        s2 = v.get("2")
        if s2:
            print(f"  {fn:24} dR(s2)={s2['residual_delta']:+.3f} "
                  f"CI={s2['residual_ci95']}  dR(s0)={v.get('0', {}).get('residual_delta', float('nan')):+.3f} "
                  f"dR(s1)={v.get('1', {}).get('residual_delta', float('nan')):+.3f}")
    if "overall" in out["residual_s2"]:
        o = out["residual_s2"]["overall"]
        print(f"  {'MEAN s2':24} {o['mean_delta_session2']:+.3f} "
              f"CI={o['ci95_across_functions_session2']}")

    print("\n== #3 BO budget (k=4 minus k=1, same session) ==")
    for fn, v in out["bo_budget"]["per_function"].items():
        print(f"  {fn:24} k1={v['bo_k1']:+.3f} k4={v['bo_k4']:+.3f} "
              f"dR={v['delta_k4_k1']:+.3f} CI={v['ci95_window']}")
    if "overall" in out["bo_budget"]:
        o = out["bo_budget"]["overall"]
        print(f"  {'MEAN':24} {o['mean_delta_k4_k1']:+.3f} "
              f"CI={o['ci95_across_functions']}")
    print("\n写盘:", OUT)


if __name__ == "__main__":
    main()
