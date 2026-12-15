"""主体真机结果的修正分析（不覆盖冻结产物）。

修正两处统计口径：
1) 配对 bootstrap：同一 (function, session, window) 内比较策略，而不是把 192 行当独立样本。
2) probe/deploy 计数：row 里是**累计值**，按 episode 取最后一个窗口，而不是跨行求和；
   BO 的计数在原 JSON 缺失，从 scale 日志恢复。
输出 results/paper/real_main_paired.json。
"""
import json
import os
import re

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL = os.path.join(ROOT, "results", "realtime")
OUT = os.path.join(ROOT, "results", "paper", "real_main_paired.json")
FUNCS = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
         "xfb_text_encrypt", "xfb_multimedia_resnet"]
BASE = "history_correct"
LOGS = [os.path.join(REAL, "scale_run.log"), os.path.join(REAL, "scale_run_resume.log")]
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


def load(fn, tag=""):
    name = f"ow_c_{tag + '_' if tag else ''}{fn}_sine.json"
    d = json.load(open(os.path.join(REAL, name)))
    rows = d["rows"]
    pols = []
    for r in rows:
        if r["policy"] not in pols:
            pols.append(r["policy"])
    block = d["windows"] * len(pols)
    for i, r in enumerate(rows):
        if "session" not in r:
            r["session"] = i // block
    return d, rows, pols


def parse_bo_logs():
    """(fn, session, t) -> (cum_probes, cum_deploys) for BO lines."""
    hdr = re.compile(r"=====\s+(\S+)\s+session\s+(\d+)\s+=====")
    line = re.compile(r"\[(?P<pol>[\w_]+)\s*\].*?\bt=\s*(?P<t>\d+).*?"
                      r"probes=(?P<p>\d+)\s+deploys=(?P<d>\d+)")
    out, cur, sess = {}, None, None
    for path in LOGS:
        if not os.path.exists(path):
            continue
        for ln in open(path, errors="ignore"):
            m = hdr.search(ln)
            if m:
                cur, sess = m.group(1), int(m.group(2))
                continue
            m = line.search(ln)
            if m and cur and sess is not None and m.group("pol") == "bo_online":
                out[(cur, sess, int(m.group("t")))] = (int(m.group("p")), int(m.group("d")))
    return out


def mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def analyse(fn, bo, tag=""):
    d, rows, pols = load(fn, tag)
    windows = d["windows"]
    by = {}
    for r in rows:
        by.setdefault((r["session"], r["t"]), {})[r["policy"]] = r
    keys = sorted(by)

    # 修正 BO 计数：按 (fn, session, t) 恢复
    for (s, t), m in by.items():
        r = m.get("bo_online")
        if r is not None and (fn, s, t) in bo:
            # 先存到 row 的非持久字段，供计数使用
            r["_bo_probes"], r["_bo_deploys"] = bo[(fn, s, t)]

    # episode 级 probes/deploys
    ep = {}
    for (s, pol) in {(s, p) for (s, _t) in keys for p in pols}:
        cand = [(t, by[(s, t)].get(pol)) for (ss, t) in keys
                if ss == s and by[(s, t)].get(pol) is not None]
        if not cand:
            continue
        t, r = max(cand, key=lambda x: x[0])
        if pol == "bo_online" and "_bo_probes" in r:
            ep[(s, pol)] = (r["_bo_probes"], r["_bo_deploys"])
        elif pol in ("history_correct", "correct_probe", "probe_random_order", "bo_online"):
            ep[(s, pol)] = (int(r.get("probe_invocations", 0)),
                            int(r.get("deploy_count", 0)))
        else:
            ep[(s, pol)] = (0, 0)

    out = {"windows": windows, "sessions": sorted({s for s, _ in keys}),
           "policies": {}, "paired_vs_history": {}}

    for pol in pols:
        rr = [by[k][pol]["reward"] for k in keys if pol in by[k]]
        ss = [by[k][pol]["success"] for k in keys if pol in by[k]]
        ll = [by[k][pol]["mean_lat_ms"] for k in keys if pol in by[k]]
        pr = [ep[(s, pol)][0] for s in sorted({s for s, _ in keys}) if (s, pol) in ep]
        dp = [ep[(s, pol)][1] for s in sorted({s for s, _ in keys}) if (s, pol) in ep]
        out["policies"][pol] = {
            "reward": round(mean(rr), 5), "success": round(mean(ss), 4),
            "lat_ms": round(mean(ll), 1),
            "probes_per_ep": round(mean(pr), 2), "deploys_per_ep": round(mean(dp), 2),
            "probes_per_window": round(mean(pr) / windows, 3),
            "n_windows": len(rr),
        }

    # 配对差值（同一 session/window）
    for pol in pols:
        if pol == BASE:
            continue
        diffs, pairs = [], []
        for k in keys:
            if pol in by[k] and BASE in by[k]:
                diffs.append(by[k][pol]["reward"] - by[k][BASE]["reward"])
                pairs.append(k)
        if not diffs:
            continue
        lo, hi = boot_ci(diffs)
        # session-cluster sensitivity
        by_s = {}
        for (s, t), dv in zip(pairs, diffs):
            by_s.setdefault(s, []).append(dv)
        s_means = [mean(v) for v in by_s.values()]
        slo, shi = boot_ci(s_means)
        out["paired_vs_history"][pol] = {
            "delta": round(mean(diffs), 5),
            "ci95_window": [round(lo, 5), round(hi, 5)],
            "ci95_session_cluster": [round(slo, 5), round(shi, 5)],
            "n_pairs": len(diffs),
        }
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="读取 ow_c_<tag>_<fn>_sine.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--logs", nargs="*", default=None)
    a = ap.parse_args()
    global OUT, LOGS
    if a.logs:
        LOGS = a.logs
    if a.out:
        OUT = a.out
    elif a.tag:
        OUT = os.path.join(ROOT, "results", "paper", f"real_main_paired_{a.tag}.json")
    bo = parse_bo_logs()
    result = {"meta": {
        "base": BASE, "bootstrap": BOOT,
        "note": "paired within (function, session, window); session-cluster CI is a "
                "coarse sensitivity check (3 sessions). probes/deploys are per-episode "
                "totals (last window), not sums of cumulative rows; BO recovered from logs.",
        "source": f"results/realtime/ow_c_*{a.tag}_sine.json",
    }, "functions": {}}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pooled = {}
    print(f"{'function':24} {'policy':20} {'R':>7} {'succ':>6} {'lat':>7} "
          f"{'pr/ep':>6} {'dp/ep':>6} {'dR':>7} {'CI':>18}")
    for fn in FUNCS:
        path = os.path.join(REAL, f"ow_c_{a.tag + '_' if a.tag else ''}{fn}_sine.json")
        if not os.path.exists(path):
            print(f"{fn:24} (missing)")
            continue
        try:
            r = analyse(fn, bo, a.tag)
        except Exception as e:
            print(f"{fn:24} (skip: {e})")
            continue
        result["functions"][fn] = r
        for pol in r["policies"]:
            p = r["policies"][pol]
            d = r["paired_vs_history"].get(pol, {})
            print(f"{fn:24} {pol:20} {p['reward']:+7.3f} {p['success']:6.3f} "
                  f"{p['lat_ms']:7.0f} {p['probes_per_ep']:6.1f} {p['deploys_per_ep']:6.1f} "
                  f"{d.get('delta', float('nan')):+7.3f} "
                  f"{str(d.get('ci95_window', '')):>18}")
            if pol != BASE:
                pooled.setdefault(pol, []).append(d["delta"])
        print()

    result["overall"] = {}
    for pol, ds in pooled.items():
        lo, hi = boot_ci(ds)
        result["overall"][pol] = {"mean_delta": round(mean(ds), 5),
                                  "ci95_across_functions": [round(lo, 5), round(hi, 5)],
                                  "n_functions": len(ds)}
    json.dump(result, open(OUT, "w"), indent=1, ensure_ascii=False)

    print("===== overall (mean of per-function paired deltas) =====")
    for pol, v in sorted(result["overall"].items(), key=lambda kv: -kv[1]["mean_delta"]):
        print(f"  {pol:20} {v['mean_delta']:+.3f}  CI={v['ci95_across_functions']}")
    print("\n写盘:", OUT)


if __name__ == "__main__":
    main()
