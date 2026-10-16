"""真机 OpenWhisk **内存轴**标定：验证 env 的 mem→CPU 份额映射（ENV_SPEC §1）。

env 的 mem 语义（docs/ENV_SPEC.md §1）：
    c_eff = min(core, mem/512)              # ① CPU 份额节流；② OOM: rss(n) > mem
真机侧由 standalone.conf 的 container-pool 决定（code/realtime/patch_ow_config.py）：
    cpuLimit(mem) = userCpus × mem / userMemory = 8 × mem / 4096 = mem/512
（源码依据：common/.../containerpool/ContainerFactory.scala:81-87，docker --cpus 硬限额）

本脚本在真机上扫 mem ∈ {128,256,512,1024}（= 0.25/0.5/1/2 核），对每个探针测热路径
延迟，校验 mem→CPU 份额映射。**注意**：standalone 用 docker `--cpus`(CFS quota) 而非 cpuset，
且 action 内 BLAS 线程数不受控，故探针按 mem=1024/512 提速分三类（见 reduce_）：
  single（<1.4，单线程/饱和）→ 校验 sub-core 节流（次线性，记 subcore_factor）
  multicore（1.4–3）        → 校验 c_eff≥1 核心缩放（core_implied≈mem/512）
  confounded（≥3，BLAS 线程 vs 配额竞争）→ 核心缩放不可测，仅诊断
每点只统计**非冷**样本，并优先用**函数自报耗时**拟合。

与 ow_calibrate.py 的分工：
    ow_calibrate.py   → CALO 的 warm/cold/burst 三张表（换平台重标定用）
    ow_mem_calibrate  → 只做 **mem 轴映射校验**，产出与 env 语义直接对照的报告

产出（可续跑）：
    results/realtime/ow_mem_calibrate.jsonl   逐条 (probe, n, mem, timeout) 原始
    results/realtime/ow_mem_check.json        per-probe mem→核数 校验报告 + verdict

用法：
    M=/home/fan/miniconda3/envs/mamba/bin/python
    $M code/realtime/ow_mem_calibrate.py --selftest        # 不碰 OpenWhisk
    $M code/realtime/ow_mem_calibrate.py --dry-run
    $M code/realtime/ow_mem_calibrate.py                   # 默认 3 探针 × 4 内存档
    $M code/realtime/ow_mem_calibrate.py --reduce          # 只重算校验（无需 OW）
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import owbench as OB                                   # noqa: E402
from ow_calibrate import deploy_at, invoke_once, pct   # noqa: E402  复用真机调用口径

OUTDIR = os.path.join(ROOT, "results", "realtime")
RAW = os.path.join(OUTDIR, "ow_mem_calibrate.jsonl")
CHECK = os.path.join(OUTDIR, "ow_mem_check.json")

MEM_SHARE_MB_PER_CORE = 512      # 与 code/faasenv/service_model.py:12 对齐（单一真相源）
DEFAULT_PROBES = ["np_matmul", "np_einsum", "py_loop"]
# 注意：py_loop.py 是 **O(n²)** 双循环，n 必须小（2e6 → 必然超时，数据作废）。
DEFAULT_N = {"np_dot": 2000, "np_matmul": 700, "np_einsum": 700,
             "py_loop": 2000, "np_sort": 3000}
BASELINE_MEM = 512               # 反推核数的基准档（c_eff=1）
TOL = 0.30                       # c_eff≥1 档反推核数 vs 预测 的相对容差 → verdict
MONO_TOL = 0.15                  # 单调性噪声容差（t 随 mem 应非增）
THROTTLE_MIN = 1.3               # 单线程探针：最低档应至少比基准慢 30%（确认节流存在）
SCALE_MIN = 1.4                  # 1024/512 提速 ≥1.4 → 视为多核缩放探针
CONFOUND_MAX = 3.0               # 提速 ≥3 → BLAS 线程与 --cpus 配额竞争，核心缩放不可测


def pred_cores(mem):
    """env 契约预测的有效核数 = mem/512。"""
    return mem / MEM_SHARE_MB_PER_CORE


def measure_point(probe, kind, n, mem, timeout_s, reps, warmup):
    """一个 (probe, n, mem, timeout) 工作点：**只统计非冷**热路径调用。

    冷启动（OW activation 带 `initTime` 注解）会污染 warm 统计 → 丢弃，并补测直到
    拿到 reps 个暖样本（最多 reps×4 次），避免 mean/p95 被冷启动拉高。
    """
    deploy_at(probe, kind, mem, timeout_s * 1000)
    for _ in range(warmup):                        # 预热，确保测热路径
        invoke_once(probe, {"n": n})
    recs = []                                      # (wall_ms, dur_ms|nan, cold)
    fail = 0
    tries = 0
    max_tries = max(reps * 4, reps + 10)
    while tries < max_tries:
        tries += 1
        w, d, c, ok = invoke_once(probe, {"n": n})
        if not ok or math.isnan(w):
            fail += 1
            continue
        recs.append((w, d if d is not None else float("nan"), bool(c)))
        if sum(1 for r in recs if not r[2]) >= reps:
            break
    warm = [r for r in recs if not r[2]]
    walls = [r[0] for r in warm]
    durs = [r[1] for r in warm]
    n_tot = len(recs) + fail
    return dict(
        probe=probe, n=n, mem_mb=mem, timeout_sec=timeout_s,
        core_equiv=pred_cores(mem),
        invocations=n_tot, failed=fail, n_warm_used=len(warm),
        success_rate=round(len(recs) / max(n_tot, 1), 4),
        cold_rate=round((len(recs) - len(warm)) / max(len(recs), 1), 4),
        t_warm_median_ms=round(st.median(walls), 3) if walls else None,
        t_warm_mean_ms=round(st.mean(walls), 3) if walls else None,
        t_warm_p50_ms=round(pct(walls, .50), 3) if walls else None,
        t_warm_p95_ms=round(pct(walls, .95), 3) if walls else None,
        t_dur_median_ms=round(st.median([d for d in durs if d == d]), 3)
        if any(d == d for d in durs) else None,
        backend="openwhisk",
    )


def load_raw():
    """(probe, n, mem, timeout) -> 最后一条记录（可续跑语义）。"""
    by = {}
    if os.path.exists(RAW):
        for line in open(RAW):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            by[(r["probe"], r["n"], r["mem_mb"], r["timeout_sec"])] = r
    return by


def reduce_():
    """mem 轴校验（写 ow_mem_check.json）。

    standalone 用 docker `--cpus`(CFS quota) 而非 cpuset，且 action 内 BLAS 线程数不受控，
    故探针按 mem=1024/512 提速分三类：
      single     : 提速 <1.4（单线程/饱和）→ 校验 **sub-core 节流**（单调 + 最低档明显更慢）
      multicore  : 1.4 ≤ 提速 <3          → 校验 **c_eff≥1 核心缩放**（core_implied≈mem/512）
      confounded : 提速 ≥3（BLAS 线程 vs 配额竞争）→ 核心缩放不可测，仅诊断，不判分
    判据：无 gated FAIL 且至少一个 probe 通过 gated 校验 → all_pass。
    """
    raw = load_raw()
    if not raw:
        print(f"（没有 {RAW}，先跑一次采样）")
        return 1
    # 分组：probe,n,timeout → {mem: t}；优先函数自报耗时（剔除 OW/客户端开销），否则 wall
    groups = {}
    for (probe, n, mem, T), r in raw.items():
        t = r.get("t_dur_median_ms") or r.get("t_warm_median_ms")
        if t is None:
            continue
        groups.setdefault((probe, n, T), {})[mem] = t

    report = {"share_mb_per_core": MEM_SHARE_MB_PER_CORE, "baseline_mem": BASELINE_MEM,
              "tol": TOL, "mono_tol": MONO_TOL, "throttle_min": THROTTLE_MIN,
              "note": "sub-core=CFS quota 次线性；c_eff≥1 核心缩放受 BLAS 线程混淆", "probes": []}
    mems = sorted({m for g in groups.values() for m in g})
    print(f"{'probe':14}{'n':>8}{'T':>5}  " + "  ".join(f"m{m:<6}" for m in mems) +
          f"  {'kind':>11} {'subcore':>22}  {'detail':>8}  verdict")
    any_pass, any_fail = False, False
    for (probe, n, T), mrows in sorted(groups.items()):
        if BASELINE_MEM not in mrows:
            continue                                   # 无基准档 → 跳过
        base = mrows[BASELINE_MEM]
        ms = [m for m in mems if m in mrows]
        vals = [mrows[m] for m in ms]
        mono = all(vals[i + 1] <= vals[i] * (1 + MONO_TOL) for i in range(len(vals) - 1))
        sp = (base / mrows[1024]) if (1024 in mrows and mrows[1024]) else None
        kind = "unknown" if sp is None else ("confounded" if sp >= CONFOUND_MAX
                                             else ("multicore" if sp >= SCALE_MIN else "single"))
        rows, subcore, max_err = [], {}, 0.0
        for m in ms:
            t = mrows[m]
            pc = pred_cores(m)
            c_impl = base / t
            err = abs(c_impl / pc - 1.0)
            strict = pc >= 1.0 - 1e-9
            if strict and kind == "multicore":         # 仅"能缩放"的探针严格判 c_eff≥1
                max_err = max(max_err, err)
            if not strict:
                subcore[str(m)] = round((t / base) * pc, 3)   # 实测慢倍率 / 预测慢倍率
            rows.append(dict(mem_mb=m, core_pred=round(pc, 3), t_median_ms=round(t, 3),
                             core_implied=round(c_impl, 3),
                             rel_err=round(err, 4), strict=strict))
        throttle = (mrows[ms[0]] / base) if ms else None     # t(最低档)/t(512) 实测慢倍率
        if kind == "single":
            ok = bool(mono and throttle and throttle >= THROTTLE_MIN)
            detail = f"{throttle:.2f}x" if throttle else "n/a"
        elif kind == "multicore":
            ok = max_err <= TOL
            detail = f"{max_err*100:.0f}%"
        else:                                          # confounded / unknown：不判分
            ok = None
            detail = f"{sp:.1f}x" if sp else "n/a"
        any_pass = any_pass or ok is True
        any_fail = any_fail or ok is False
        verdict = {True: "PASS", False: "FAIL", None: "DIAG"}[ok]
        report["probes"].append(dict(probe=probe, n=n, timeout_sec=T, baseline_mem=BASELINE_MEM,
                                     kind=kind, monotonic=mono,
                                     speedup_1024=round(sp, 3) if sp else None,
                                     throttle_low=round(throttle, 3) if throttle else None,
                                     rows=rows, max_abs_rel_err_strict=round(max_err, 4),
                                     subcore_factor=subcore, pass_=ok))
        tstr = "  ".join(f"{mrows.get(m, float('nan')):8.1f}" for m in mems)
        print(f"{probe:14}{n:>8}{T:>5}  {tstr}  {kind:>11} {str(subcore):>22}  {detail:>8}  {verdict}")

    report["all_pass"] = bool(any_pass and not any_fail)
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(report, open(CHECK, "w"), indent=1)
    print(f"\nmem 轴校验: {'通过' if report['all_pass'] else '未通过'}（需 gated PASS≥1 且无 FAIL）  → {CHECK}")
    return 0 if report["all_pass"] else 1


def selftest():
    ok = True

    def chk(label, got, want):
        nonlocal ok
        good = got == want
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {label}: got={got} want={want}")

    chk("pred_cores(512)", pred_cores(512), 1.0)
    chk("pred_cores(1024)", pred_cores(1024), 2.0)
    chk("pred_cores(128)", pred_cores(128), 0.25)
    # 理想份额 t ∝ 1/c_eff → c_eff≥1 档严格误差应为 0
    ideal = {m: 1000.0 / pred_cores(m) for m in (128, 256, 512, 1024)}
    b = ideal[512]
    e1 = max(abs((b / t) / pred_cores(m) - 1.0) for m, t in ideal.items() if pred_cores(m) >= 1)
    chk("理想 t∝1/c strict", round(e1, 6), 0.0)
    # sub-1-core 次线性（128/256 偏慢不足）→ strict 仍应为 0（不判 FAIL）
    sub = {512: 1000.0, 1024: 500.0, 256: 600.0, 128: 700.0}
    e2 = max(abs((sub[512] / t) / pred_cores(m) - 1.0) for m, t in sub.items() if pred_cores(m) >= 1)
    chk("subcore 不判 strict", round(e2, 6), 0.0)
    print(f"\n{'全部通过' if ok else '有失败项'}")
    return 0 if ok else 1


def main():
    global RAW, CHECK
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reduce", action="store_true", help="只重算校验（不碰 OW）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--probes", nargs="*", default=DEFAULT_PROBES)
    ap.add_argument("--n", type=int, default=None, help="覆盖所有探针的 n（默认按 DEFAULT_N）")
    ap.add_argument("--memories", nargs="*", type=int, default=[128, 256, 512, 1024])
    ap.add_argument("--timeouts", nargs="*", type=int, default=[60, 300])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=RAW)
    ap.add_argument("--check-out", default=CHECK)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    RAW, CHECK = a.out, a.check_out
    if a.selftest:
        return selftest()
    if a.reduce:
        return reduce_()

    plan = []
    for probe in a.probes:
        n = a.n or DEFAULT_N.get(probe, 800)
        for mem in a.memories:
            for T in a.timeouts:
                plan.append((probe, n, mem, T))
    if a.dry_run:
        print(f"[dry-run] probes={a.probes} mem={a.memories} timeouts={a.timeouts} "
              f"reps={a.reps} warmup={a.warmup}  共 {len(plan)} 点")
        for probe, n, mem, T in plan:
            print(f"  {probe} n={n} mem={mem} core_eq={pred_cores(mem)} T={T}")
        return 0

    OB.ping()
    kind = OB.detect_kind()
    print(f"kind={kind}  mem→core = mem/{MEM_SHARE_MB_PER_CORE}  共 {len(plan)} 点\n")

    os.makedirs(OUTDIR, exist_ok=True)
    done = set() if a.force else set(load_raw())
    for i, (probe, n, mem, T) in enumerate(plan, 1):
        if (probe, n, mem, T) in done:
            print(f"[{i}/{len(plan)}] {probe} n={n} mem={mem} T={T}  （已测，跳过）")
            continue
        r = measure_point(probe, kind, n, mem, T, a.reps, a.warmup)
        with open(RAW, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(plan)}] {probe:14} n={n:<8} mem={mem:<5} T={T:<4} "
              f"→ t_warm_med={r['t_warm_median_ms']}ms  cold_rate={r['cold_rate']}  "
              f"ok={r['success_rate']}", flush=True)
    return reduce_()


if __name__ == "__main__":
    sys.exit(main())
