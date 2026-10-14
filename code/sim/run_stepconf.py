"""StepConf 式 profiling 基线族（INFOCOM'22 / TPDS'24）。

StepConf 的三根旋钮（本模型里的对应）：
  intra-function parallelism  -> 单实例核数 c∈{1,2,4}
  inter-function parallelism  -> 并发副本数 r∈{1..8}
  memory（∝ vCPU）            -> 定价：成本 = Σ r·c
它的估器 = **profiling + piece-wise 拟合**：对每个函数在若干配置点各跑一次，
拟合出 t(配置)，再做 SLO 分解 + 联合优化。

本脚本按"每个旋钮是否被优化"复刻它的对照基线族（同工作流/λ/SLO，同 33 组合）：
  Vanilla  ：静态，不考虑 intra/inter -> 只用默认核数(c=1)，只调副本
  Orion    ：静态，考虑 intra 不考虑 inter -> 调核数，副本固定 r=1
  COSE     ：动态，不考虑 intra/inter -> 全步同一 (c,r)
  StepConf ：动态，intra+inter 联合 -> 逐步 (c,r) = 我们的 oracle
  +Intra   ：只优化 intra（=Orion 的核数轴）
  +Inter   ：只优化 inter（=Vanilla 的副本轴）
  Ours     ：**静态预测（0 探测）** / 静态+有界探测兜底

指标：provisioned 成本、SLO 满足率、**profiling 执行次数**（StepConf 的"先跑一遍"成本）。

跑：docker run --rm --network none -v <ROOT>:/work -w /work sc-probe:base \
      python system/sim/run_stepconf.py
"""
import itertools
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_supply as S  # noqa: E402

PENALTY = 1e6


def opts_for(tms, lam, cpus, reps):
    return [o for o in S.step_options(tms, lam)
            if o[2][0] in cpus and o[2][1] in reps]


def solve(ts, lam, L, cpus_per_step, reps_per_step):
    per = [opts_for(t, lam, cpus_per_step[i], reps_per_step[i]) for i, t in enumerate(ts)]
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


def main():
    raw = {r["name"]: r for r in json.load(open(S.CORES))}
    cases = []
    for wname, steps in S.WORKFLOWS.items():
        ts = [{c: raw[n][f"t{c}"] for c in S.CPUS} for n, _ in steps]
        pred = [S.LOO.get(n, {}).get(str(nn), 0) for n, nn in steps]
        for lam in (20, 50, 100, 200):
            lat_min = S.min_latency(ts, lam)
            if lat_min is None:
                continue
            for alpha in (1.05, 1.5, 3.0):
                cases.append((wname, ts, pred, lam, lat_min * alpha))

    rows = []
    for (wname, ts, pred, lam, L) in cases:
        k = len(ts)
        ALLC, ALLR = {1, 2, 4}, {1, 2, 3, 4}
        rec = {"workflow": wname, "lam": lam, "L": round(L, 1), "k": k}
        # oracle（上界，不算 profiling 成本）
        o = solve(ts, lam, L, [ALLC] * k, [ALLR] * k)
        rec["oracle"] = o[0] if o else PENALTY
        # Vanilla：不考虑 intra -> c=1；只调 inter（副本）。profiling 只需 t@1 -> k 次
        v = solve(ts, lam, L, [{1}] * k, [ALLR] * k)
        rec["vanilla"] = v[0] if v else PENALTY
        rec["vanilla_probes"] = k
        # Orion：考虑 intra，不考虑 inter -> r=1；调核数。profiling 3 配置/步 -> 3k 次
        r1 = solve(ts, lam, L, [ALLC] * k, [{1}] * k)
        rec["orion"] = r1[0] if r1 else PENALTY
        rec["orion_probes"] = 3 * k
        rec["orion_intra_probes"] = 3 * k
        # COSE：不考虑 intra/inter -> 全步同一 (c,r)
        cs = None
        for c in (1, 2, 4):
            for rr in (1, 2, 3, 4):
                cand = solve(ts, lam, L, [{c}] * k, [{rr}] * k)
                if cand and (cs is None or cand[0] < cs):
                    cs = cand[0]
        rec["cose"] = cs if cs is not None else PENALTY
        rec["cose_probes"] = 3 * k
        # StepConf：intra+inter 联合（= oracle 质量，但要 profiling）
        sc = solve(ts, lam, L, [ALLC] * k, [ALLR] * k)
        rec["stepconf"] = sc[0] if sc else PENALTY
        rec["stepconf_probes"] = 3 * k
        # StepConf-Inter 消融：去掉 inter（副本固定 1）与去掉 intra 已由 orion/vanilla 给出
        # ours 静态：0 探测（不缩放步只许 c=1）
        allowed = [ALLC if p else {1} for p in pred]
        ov = solve(ts, lam, L, allowed, [ALLR] * k)
        rec["ours"] = ov[0] if ov else PENALTY
        # ours + 有界探测兜底：无解才探测被判"不缩放"的步
        probes = 0
        if ov is None:
            allow2 = list(allowed)
            for i in sorted([i for i, p in enumerate(pred) if not p], key=lambda i: -ts[i][1]):
                allow2[i] = ALLC
                probes += 1
                ov = solve(ts, lam, L, allow2, [ALLR] * k)
                if ov is not None:
                    break
        rec["ours_probe"] = ov[0] if ov else PENALTY
        rec["ours_probes"] = probes
        rows.append(rec)

    n = len(rows)

    def agg(key, pkey=None):
        feas = [r for r in rows if r[key] < PENALTY]
        ratio = st.median([r[key] / r["oracle"] for r in feas]) if feas else float("nan")
        probes = (sum(r[pkey] for r in rows) / n) if pkey else 0.0
        return len(feas), ratio, probes

    print(f"StepConf 式 profiling 基线族 — {n} 个 (工作流,λ,SLO) 组合\n")
    print(f"{'方法':24} {'profiling次数':>12} {'满足SLO':>9} {'成本/中位oracle':>16}")
    def line(tag, key, pkey=None, note=""):
        nf, rat, pr = agg(key, pkey)
        print(f"{tag:24} {pr:12.1f} {nf:5}/{n:<3} {rat:16.3f}  {note}")
    line("Oracle（上界）", "oracle", None, "无 profiling（用真值）")
    line("Vanilla（无 intra/inter）", "vanilla", "vanilla_probes", "只调副本")
    line("Orion（intra, 无 inter）", "orion", "orion_probes", "调核数, r=1")
    line("COSE（无 intra/inter, 动态）", "cose", "cose_probes", "全步同一配置")
    line("StepConf（intra+inter）", "stepconf", "stepconf_probes", "= oracle，但要 profiling")
    line("StepConf-Intra 消融", "orion", "orion_intra_probes", "同 Orion")
    line("Ours（静态, 0 探测）", "ours", None, "")
    line("Ours + 有界探测兜底", "ours_probe", "ours_probes", "仅无解时探测")

    print(f"\nStepConf 的 profiling 成本 = 每步 3 个配置点 × k 步（本例 3–12 次/工作流）；"
          f"\n它靠这些在线执行换到 oracle 质量；Ours 静态用 0 次，仅 {sum(r['ours_probes'] for r in rows)} 次兜底。")
    out = os.path.join(S.OUTDIR, "stepconf_baseline.json")
    os.makedirs(S.OUTDIR, exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"写盘: {out}")


if __name__ == "__main__":
    main()
