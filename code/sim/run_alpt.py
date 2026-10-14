"""真实开源基线：AWS Lambda Power Tuning（ALPT）忠实移植。

来源：corpora/aws-lambda-power-tuning/lambda/analyzer.js
  - 成本模型（utils.js computePrice）：price = ceil(duration_ms) × minCost × (memory/minRAM)
    → 单次成本 ∝ **时长 × 内存**
  - 策略：
      cost      ：选最便宜（同价取最快）
      speed     ：选最快（同速取最便宜）
      balanced  ：最小化 w·cost/maxCost + (1-w)·dur/maxDur（默认 w=0.5）
  做法：对每个函数把所有内存档都跑一遍（这里 3 档 = c∈{1,2,4}），再按策略选档。

映射到本 sim：内存↔核数 c；单步服务时间 s(c)=t_{c}；单次成本 ∝ c·s(c)。
ALPT 只决定"每步给几核"；副本数按"最小可行"导出（与我们其他基线同口径）。

跑：docker run --rm --network none -v <ROOT>:/work -w /work sc-probe:base \
      python system/sim/run_alpt.py
"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_supply import (CPUS, REPLICAS, WORKFLOWS, erlang_c, solve,  # noqa: E402
                        min_latency, ours_static, ours_probe, CORES, LOO)


def alpt_choose(tms, strategy="cost", w=0.5):
    """忠实移植 ALPT 的选档：在 c∈CPUS 上按策略选 c*。"""
    stats = [{"power": c, "duration": tms[c] / 1000.0, "cost": c * (tms[c] / 1000.0)} for c in CPUS]
    if strategy == "cost":
        best = min(stats, key=lambda x: (x["cost"], x["duration"]))
    elif strategy == "speed":
        best = min(stats, key=lambda x: (x["duration"], x["cost"]))
    else:  # balanced
        mc = max(x["cost"] for x in stats) or 1.0
        md = max(x["duration"] for x in stats) or 1.0
        best = min(stats, key=lambda x: w * x["cost"] / mc + (1 - w) * x["duration"] / md)
    return best["power"]


def main():
    raw = {r["name"]: r for r in json.load(open(CORES))}
    print("真实基线 ALPT（AWS Lambda Power Tuning，忠实移植）vs Ours\n")
    rows = []
    for wname, steps in WORKFLOWS.items():
        ts = [{c: raw[n][f"t{c}"] for c in CPUS} for n, _ in steps]
        pred = [LOO.get(n, {}).get(str(nn), 0) for n, nn in steps]
        for lam in (20, 50, 100, 200):
            lat_min = min_latency(ts, lam)
            if lat_min is None:
                continue
            for alpha in (1.05, 1.5, 3.0):
                L = lat_min * alpha
                res = {}
                # Ours：静态裁剪（0 探测）
                res["ours"], _ = ours_static(ts, lam, L, pred)
                res["ours_fb"], nprobe = ours_probe(ts, lam, L, pred)
                # ALPT 三种策略（都需扫全部档 = 3 次/步）
                for stg in ("cost", "speed", "balanced"):
                    cs = [alpt_choose(t, stg) for t in ts]
                    res["alpt_" + stg] = solve(ts, lam, L, [{c} for c in cs])
                res["oracle"] = solve(ts, lam, L, [{1, 2, 4}] * len(ts))
                rows.append({"wf": wname, "lam": lam, "alpha": alpha, "L": round(L, 1),
                             "k": len(steps), **{k: (v[0] if v else None) for k, v in res.items()},
                             "ours_probe": nprobe})

    def agg(key):
        ok = [r for r in rows if r.get(key)]
        sat = len(ok) / len(rows) * 100
        # 成本比（相对 oracle，共同可行子集）
        both = [r for r in rows if r.get(key) and r.get("oracle")]
        ratio = st.median([r[key] / r["oracle"] for r in both]) if both else float("nan")
        match = sum(1 for r in both if r[key] == r["oracle"])
        return sat, ratio, match, len(both)

    print(f"{'方法':22} {'SLO满足':>8} {'成本/中位oracle':>15} {'命中oracle':>10} {'探测/工作流':>11}")
    probes = {"ours": 0.0, "ours_fb": st.mean([r["ours_probe"] / r["k"] for r in rows]),
              "alpt_cost": 3.0, "alpt_speed": 3.0, "alpt_balanced": 3.0, "oracle": 0.0}
    labels = {"ours": "Ours(静态0探测)", "ours_fb": "Ours+兜底", "alpt_cost": "ALPT-cost",
              "alpt_speed": "ALPT-speed", "alpt_balanced": "ALPT-balanced", "oracle": "Oracle"}
    summary = {}
    for key in ("ours", "ours_fb", "alpt_cost", "alpt_speed", "alpt_balanced", "oracle"):
        sat, ratio, match, n = agg(key)
        summary[key] = dict(slo_sat_pct=round(sat, 1), cost_over_oracle=round(ratio, 3),
                            oracle_hits=f"{match}/{n}", probes_per_workflow=probes[key])
        print(f"{labels[key]:22} {sat:7.1f}% {ratio:15.3f} {match:5}/{n:<4} {probes[key]:11.1f}")
    import json as _json
    _out = os.environ.get("SIM_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "results", "sim"))
    os.makedirs(_out, exist_ok=True)
    _json.dump(summary, open(os.path.join(_out, "alpt_baseline.json"), "w"), indent=1, ensure_ascii=False)
    print(f"\n写盘: {os.path.join(_out, 'alpt_baseline.json')}")
    print(f"\n（{len(rows)} 个 (工作流,λ,SLO) 组合；ALPT 探测 = 每步扫 {len(CPUS)} 档 × 步数）")


if __name__ == "__main__":
    main()
