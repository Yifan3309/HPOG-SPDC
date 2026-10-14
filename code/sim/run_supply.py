"""第二决策轴（供给）：每步联合选 (核数 c∈{1,2,4}, 副本数 r∈{1..4})。

动机：现有系统只做"每步 1 vs 4 核"。真实 serverless 的供给轴是
**provisioned concurrency（副本）**，且"上核"与"上副本"存在权衡：
  - 上核：单请求更快（尾延迟↓），但每个副本更贵（内存∝CPU，故单价∝c）；
  - 上副本：吞吐↑，但常驻成本线性增长。

模型（线性流水线，端到端 = Σ 各步延迟）：
  - 到达率 λ（工作流实例/秒，Poisson）；每步都要处理每个实例。
  - 步骤延迟 = 服务时间 s_i(c) + 排队等待（M/M/c，Erlang-C）。
  - provisioned 成本 = Σ_i r_i · c_i（内存∝CPU 定价的归一化）。
  - 约束：端到端期望延迟 ≤ SLO。

决策：
  uniform ：全步同一 (c, r)（取最优）
  oracle  ：每步各自最优（暴力枚举，步数≤4）
  ours    ：用 HPOG 的"是否吃多核 + 回归缩放倍数"**裁剪动作空间**
            （预测不缩放的步只允许 c=1），再暴力枚举；0 探测。

数据：analysis/prescreen/results/coresweep_raw.json（t@1/t@2/t@4）+ LOO 预测。

跑：docker run --rm --network none -v <ROOT>:/work -w /work sc-probe:base \
      python system/sim/run_supply.py
"""
import itertools
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))      # serverless_exp/
DATA = os.path.join(HERE, "data")
OUTDIR = os.environ.get("SIM_OUT", os.path.join(ROOT, "results", "sim"))
# ⚠️ 用 **cpuset** 口径（--cpus 会虚高核加速，见 docs/PROTOCOL.md）
CORES = os.environ.get("CORES_FILE", os.path.join(DATA, "coresweep_cpuset_raw.json"))
LOO = json.load(open(os.path.join(DATA, "loo_predictions.json")))
SPD = json.load(open(os.path.join(DATA, "loo_speedup.json")))

CPUS = [1, 2, 4]
REPLICAS = [1, 2, 3, 4]

WORKFLOWS = {
    "S1_numeric":  [("np_dot", 500), ("np_einsum", 500), ("np_sort", 1000)],
    "S2_mixed":    [("np_matmul", 500), ("np_fft", 1000), ("py_sort", 500_000)],
    "S3_flat":     [("np_einsum", 500), ("np_rfft", 1000), ("th_queue", 500_000)],
    "S4_lapack":   [("np_svd", 300), ("np_linalg_solve", 500), ("np_argsort", 1000)],
    "S5_deep":     [("np_tensordot", 500), ("np_qr", 500), ("np_fft1d", 1000), ("py_loop", 1000)],
}


def erlang_c(c, a):
    """Erlang-C：c 个服务台、offered load a（Erlang）时的排队概率。ρ=a/c<1。"""
    if c <= 0 or a >= c:
        return 1.0
    # 用比率递推避免阶乘溢出
    inv = 1.0
    term = 1.0
    for k in range(1, c):
        term *= a / k
        inv += term
    last = term * (a / c)
    rho = a / c
    return (last / (1 - rho)) / (inv + last / (1 - rho))


def step_options(tms, lam):
    """返回该步的候选 [(cost, latency_ms, (c, r))]，剔除 ρ>=1 的不可行项。"""
    opts = []
    for c in CPUS:
        s = tms[c] / 1000.0            # 服务时间（秒）
        for r in REPLICAS:
            a = lam * s                # offered load
            if a >= r:
                continue               # 过载
            wq = erlang_c(r, a) * s / (r * (1 - a / r))
            lat = (wq + s) * 1000.0    # ms
            opts.append((r * c, lat, (c, r)))
    return opts


def solve(steps, lam, L, allowed_c):
    """暴力枚举每步选项，返回 (cost, e2e_latency, config) 最小成本解；无解返回 None。"""
    per = [step_options(t, lam) for t in steps]
    per = [[o for o in opts if o[2][0] in allowed_c[i]] for i, opts in enumerate(per)]
    if any(not o for o in per):
        return None
    best = None
    for combo in itertools.product(*per):
        e2e = sum(o[1] for o in combo)
        if e2e <= L:
            cost = sum(o[0] for o in combo)
            if best is None or cost < best[0]:
                best = (cost, e2e, [o[2] for o in combo])
    return best


def ours_static(ts, lam, L, pred):
    """纯静态：预测不缩放的步只许 c=1（0 探测）。"""
    allowed = [{1, 2, 4} if p else {1} for p in pred]
    return solve(ts, lam, L, allowed), 0


def ours_probe(ts, lam, L, pred, max_probe=None):
    """诚实兜底：静态裁剪无解时，才按 t@1 从大到小**逐个探测**被判"不缩放"的步
    （探测 = 实测该步的 t@2/t@4，代价 1 次执行），直到可解。
    返回 (解, 探测次数)。注意：探测使用实测曲线 —— 这是有代价的在线测量，不是免费。"""
    allowed = [{1, 2, 4} if p else {1} for p in pred]
    r = solve(ts, lam, L, allowed)
    if r is not None:
        return r, 0
    pruned = sorted([i for i, p in enumerate(pred) if not p], key=lambda i: -ts[i][1])
    probes = 0
    for i in pruned:
        allowed[i] = {1, 2, 4}
        probes += 1
        r = solve(ts, lam, L, allowed)
        if r is not None:
            return r, probes
        if max_probe and probes >= max_probe:
            break
    return None, probes


def min_latency(steps, lam):
    """全局最小可达端到端延迟（不设成本目标），用作最紧 SLO 基准。"""
    per = [step_options(t, lam) for t in steps]
    if any(not o for o in per):
        return None
    return min(sum(o[1] for o in combo) for combo in itertools.product(*per))


def print_row(wname, lam, alpha, L, uni, orc, our, pred, spd, fallback=None, probes=0):
    def f(x):
        return f"{x[0]:>3d}({x[1]:6.0f}ms){x[2]}" if x else "—"
    tag = "" if fallback is None else f"  ⤷探测兜底({probes}次)={f(fallback)}"
    print(f"{wname:11} λ={lam:4} α={alpha:<4} SLO={L:7.0f}ms "
          f"uniform={f(uni)}\n{'':11} oracle={f(orc)}\n{'':11} ours  ={f(our)}{tag}  "
          f"pred={pred} spd={[round(s, 2) for s in spd]}")


def main():
    raw = {r["name"]: r for r in json.load(open(CORES))}
    print(f"核-副本联合供给决策  动作 (c,r) c∈{CPUS} r∈{REPLICAS}  成本=Σ r·c\n")
    results = {}
    for wname, steps in WORKFLOWS.items():
        names = [s[0] for s in steps]
        ts = [{c: raw[n][f"t{c}"] for c in CPUS} for n, _ in steps]
        pred = [LOO.get(n, {}).get(str(nn), 0) for n, nn in steps]
        spd = [SPD.get(n, {}).get(str(nn), 1.0) for n, nn in steps]
        for lam in (20, 50, 100, 200):
            lat_min = min_latency(ts, lam)
            if lat_min is None:
                continue
            for alpha in (1.05, 1.5, 3.0):
                L = lat_min * alpha
                uni_best = None
                for c in CPUS:
                    for r in REPLICAS:
                        per = []
                        for t in ts:
                            s = t[c] / 1000.0
                            a = lam * s
                            if a >= r:
                                per = None
                                break
                            wq = erlang_c(r, a) * s / (r * (1 - a / r))
                            per.append((r * c, (wq + s) * 1000.0))
                        if per is None:
                            continue
                        e2e = sum(x[1] for x in per)
                        if e2e <= L:
                            cost = sum(x[0] for x in per)
                            if uni_best is None or cost < uni_best[0]:
                                uni_best = (cost, e2e, [(c, r)] * len(ts))
                orc = solve(ts, lam, L, [{1, 2, 4}] * len(ts))
                ours_allowed = [{1, 2, 4} if p else {1} for p in pred]
                our, _ = ours_static(ts, lam, L, pred)
                our_fb, nprobe = ours_probe(ts, lam, L, pred)
                print_row(wname, lam, alpha, L, uni_best, orc, our, pred, spd,
                          fallback=our_fb if our is None else None,
                          probes=(nprobe if our is None else 0))
                if uni_best and orc:
                    save = (uni_best[0] - orc[0]) / uni_best[0] * 100
                    ours_save = (uni_best[0] - our[0]) / uni_best[0] * 100 if our else None
                    results.setdefault(wname, []).append(
                        {"lam": lam, "alpha": alpha, "L": round(L, 1),
                         "uniform": uni_best[0], "oracle": orc[0],
                         "ours": our[0] if our else None,
                         "ours_fallback": our_fb[0] if our_fb else None,
                         "probes": nprobe,
                         "infeasible_pruned": our is None,
                         "oracle_save_pct": round(save, 1),
                         "ours_save_pct": round(ours_save, 1) if ours_save is not None else None})
            print()

    # 汇总：oracle 相对 uniform 的节省 + ours 是否追平 oracle
    print("=" * 90)
    print("汇总（oracle/ours 相对 uniform 的 provisioned 成本节省）：")
    tot = [r for v in results.values() for r in v]
    if tot:
        import statistics as stt
        print(f"  行数 {len(tot)}")
        print(f"  oracle 相对 uniform 省: 中位 {stt.median(r['oracle_save_pct'] for r in tot):.1f}%  "
              f"最大 {max(r['oracle_save_pct'] for r in tot):.1f}%")
        feas = [r for r in tot if r["ours_save_pct"] is not None]
        infeas = [r for r in tot if r["infeasible_pruned"]]
        match = sum(1 for r in feas if abs(r["ours_save_pct"] - r["oracle_save_pct"]) < 0.5)
        print(f"  ours（预测裁剪）: 可行行 {len(feas)}，其中追平 oracle {match}；"
              f"因裁剪无解 {len(infeas)} 行")
        fb = [r for r in tot if r["infeasible_pruned"]]
        rescued = [r for r in fb if r["ours_fallback"] is not None]
        total_probes = sum(r["probes"] for r in fb)
        print(f"  ours+探测兜底（无解才探测）: 救回 {len(rescued)}/{len(infeas)} 无解行，"
              f"总代价 {total_probes} 次探测（{total_probes/max(len(rescued),1):.1f} 次/行）")
        print("  注：静态(0探测)满足率 = %d/%d；兜底要用**实测**曲线，是有代价的在线探测。" %
              (len(feas), len(tot)))
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(results, open(os.path.join(OUTDIR, "supply_axis_result.json"), "w"), indent=1)
    print(f"写盘: {os.path.join(OUTDIR, 'supply_axis_result.json')}")


if __name__ == "__main__":
    main()
