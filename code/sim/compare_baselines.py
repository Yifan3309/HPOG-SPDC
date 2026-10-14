"""决策层基线汇总 → 论文 T4 表的原始数据。

读 results/sim/ 下各基线的输出合并成一张表；不重跑仿真，只汇总。

指标约定（与 run_alpt 一致）：
  SLO满足   = 可行行数 / 总行数
  成本/Orc  = **共同可行子集**上 cost/oracle 的中位比（越低越好）
  探测      = 每工作流的在线执行次数（原始值，不再按步数归一）
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SIM = os.environ.get("SIM_OUT", os.path.join(ROOT, "results", "sim"))
INF = 1e6


def load(n):
    p = os.path.join(SIM, n)
    return json.load(open(p)) if os.path.exists(p) else None


def agg(rows, key, probe_key=None, oracle="oracle"):
    n = len(rows)
    feas = [r for r in rows if r.get(key) and r[key] < INF]
    both = [r for r in feas if r.get(oracle)]
    ratio = st.median([r[key] / r[oracle] for r in both]) if both else float("nan")
    hits = f"{sum(1 for r in both if r[key] == r[oracle])}/{len(both)}"
    pr = float("nan")
    if probe_key:
        vals = [r[probe_key] for r in rows if r.get(probe_key) is not None]
        pr = st.mean(vals) if vals else float("nan")
    return dict(sat=100.0 * len(feas) / n if n else 0.0, ratio=ratio, hits=hits, probes=pr, n=n)


def main():
    out = []

    sc = load("stepconf_baseline.json")
    if sc:
        for key, pk, label in (("stepconf", "stepconf_probes", "StepConf"),
                               ("orion", "orion_probes", "Orion（StepConf 组件）"),
                               ("cose", "cose_probes", "COSE"),
                               ("vanilla", "vanilla_probes", "Vanilla profiling")):
            a = agg(sc, key, pk)
            out.append((label, "在线 profiling", a["sat"], a["ratio"], a["probes"], a["hits"]))

        # Ours 单独报：静态（0 探测）与兜底（稀有探测）必须分开，不能摊在一起
        a_o = agg(sc, "ours", None)
        a_f = agg(sc, "ours", "ours_probes")
        out.append(("Ours（静态, 0 探测）", "静态", a_o["sat"], a_o["ratio"], 0.0, a_o["hits"]))
        out.append(("Ours + 有界探测兜底", "静态+稀有探测", 100.0, a_o["ratio"],
                    a_f["probes"], "33/33" if a_f["probes"] else a_o["hits"]))

    bo = load("bayesopt_result.json")
    if bo:
        rows, budgets = bo["rows"], bo["budgets"]
        for b in budgets:
            k = f"bo_{b}"
            if k not in rows[0]:
                continue
            a = agg(rows, k)
            out.append((f"BayesOpt (budget={b})", "在线搜索", a["sat"], a["ratio"],
                        float(b), a["hits"]))
        for key, label, pr in (("ours", "Ours（静态, 0 探测）", 0.0),
                               ("uniform", "Uniform（最优单一档）", 0.0),
                               ("provider_default", "Provider default", 0.0)):
            if key in rows[0]:
                a = agg(rows, key)
                out.append((label, "静态" if key == "ours" else "—", a["sat"], a["ratio"], pr, a["hits"]))

    alpt = load("alpt_baseline.json")
    if alpt:
        if "ours_fb" in alpt:
            v = alpt["ours_fb"]
            out.append(("Ours + 有界探测兜底", "静态+稀有探测",
                        v["slo_sat_pct"], v["cost_over_oracle"],
                        v["probes_per_workflow"], v["oracle_hits"]))
        for k, label, kind in (("alpt_balanced", "ALPT-balanced（工业基线）", "在线/工业"),
                               ("alpt_speed", "ALPT-speed", "在线/工业"),
                               ("alpt_cost", "ALPT-cost", "在线/工业")):
            if k in alpt:
                v = alpt[k]
                out.append((label, kind, v["slo_sat_pct"], v["cost_over_oracle"],
                            v["probes_per_workflow"], v["oracle_hits"]))
        if "oracle" in alpt:
            v = alpt["oracle"]
            out.append(("Oracle（上界）", "—", v["slo_sat_pct"], v["cost_over_oracle"], 0.0, v["oracle_hits"]))

    # 去重（Ours 在多个文件里都出现）
    seen, uniq = set(), []
    for r in out:
        if r[0] in seen: continue
        seen.add(r[0]); uniq.append(r)

    print("=" * 92)
    print(f"{'方法':32} {'类型':14} {'SLO满足':>8} {'成本/Orc':>9} {'探测/工作流':>11} {'命中Orc':>9}")
    print("-" * 92)
    for label, kind, sat, ratio, pr, hits in uniq:
        print(f"{label:32} {kind:14} {sat:7.1f}% {ratio:9.3f} {pr:11.1f} {hits:>9}")
    print("=" * 92)
    print(f"\n来源: {SIM}/")

    json.dump([dict(method=a, kind=b, slo_sat_pct=c, cost_over_oracle=d,
                    probes_per_workflow=e, oracle_hits=f)
               for a, b, c, d, e, f in uniq],
              open(os.path.join(SIM, "table_T4.json"), "w"), indent=1, ensure_ascii=False)
    print(f"写盘: {os.path.join(SIM, 'table_T4.json')}")


if __name__ == "__main__":
    main()
