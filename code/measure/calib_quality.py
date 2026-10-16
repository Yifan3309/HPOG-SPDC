"""标定质量评估：判断 dataset/calib/profiles.json 是否足以支撑 env（ENV_SPEC §3/§6）。

评估维度（对齐 env 的真实消耗路径 service_model/service_ms + env.n_for_level）：
  A. 完整性   ：池内 5 函数、init measured、每 op 有 t2、rss 有值、口径= docker-cpuset
  B. 噪声     ：同 op 重复测量 CV（t1_all/t4_all）
  C. 跨session ：同 (name, op) 两次测量 t1 相对差（复现性）
  D. 核轴单调 ：t1>=t2>=t4（含噪声容差）
  E. n轴插值  ：res 类奇异点 LOO（留中间点用邻居预测）误差
  F. env路径  ：service_ms/rss_mb 在 n_for_level 采样点 vs 独立 log 插值参照
               （= 实现忠实度/回归检查；0% 表示与参照插值一致；n 插值误差由 E 的 LOO 反映）
  G. alpha    ：数值 n 拟合斜率 vs 契约 alpha_time；标记 interior 双重缩放风险

用法：python3 code/measure/calib_quality.py [--n-levels 3] [--json results/calib/calib_quality.json]
退出码：有 FAIL → 1，仅 WARN/全绿 → 0。
"""
import argparse
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

from faasenv.profiles import REPRESENTATIVE_POOL, load_profiles  # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402

_OPSWEEP = os.path.join(ROOT, "results", "raw", "opsweep.jsonl")

# 阈值（PASS/WARN/FAIL）；FAIL 阻断进入下一阶段
GATES = {
    "noise_sem_median": (0.05, 0.10),       # (warn, fail) 所报值(SEM=CV/√n)的不确定度
    "noise_sem_max": (0.10, 0.20),
    "xsess_median": (0.10, 0.20),
    "xsess_max": (0.25, 0.40),
    "loo_median": (0.10, 0.20),
    "loo_max": (0.25, 0.40),
    "env_median": (0.05, 0.10),
    "env_max": (0.15, 0.30),
    "alpha_abs": (0.30, 0.60),              # |alpha_fit - alpha_used|
}


def _verdict(v, warn, fail):
    if v is None:
        return "n/a"
    return "FAIL" if v > fail else ("WARN" if v > warn else "PASS")


def load_raw():
    """(name, str(op)) -> {session: row}；只收 docker 行（契约 op 恒为 str）。"""
    by = {}
    with open(_OPSWEEP) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r or r.get("backend") != "docker":
                continue
            by.setdefault((r["name"], str(r["op"])), {})[r["session"]] = r
    return by


def _ref_interp(ops, key, n):
    """独立参照：全工作点分段 log 线性插值（物理合理插值，不含 alpha 缩放）。"""
    if n <= ops[0]["n"]:
        return ops[0][key]
    if n >= ops[-1]["n"]:
        return ops[-1][key]
    for a, b in zip(ops, ops[1:]):
        if a["n"] <= n <= b["n"]:
            w = math.log(n / a["n"]) / math.log(b["n"] / a["n"])
            return a[key] * (b[key] / a[key]) ** w
    return ops[-1][key]


def _cv(vals):
    if not vals or len(vals) < 2:
        return None
    m = statistics.mean(vals)
    return statistics.pstdev(vals) / m if m > 0 else None


def _slope(vals_n, vals_t):
    """log-log 最小二乘斜率。"""
    xs = [math.log(v) for v in vals_n]
    ys = [math.log(v) for v in vals_t]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None, None
    b = num / den
    yhat = [my + b * (x - mx) for x in xs]
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return b, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-levels", type=int, default=3)
    ap.add_argument("--json", default=os.path.join(ROOT, "results", "calib", "calib_quality.json"))
    args = ap.parse_args()

    fns = {f["name"]: f for f in load_profiles()}
    sm = ServiceModel({n: FunctionProfile(f) for n, f in fns.items()})
    raw = load_raw()
    pool = sorted(REPRESENTATIVE_POOL)
    report = {"n_levels": args.n_levels, "functions": {}, "findings": []}

    # ---------- A. 完整性 ----------
    comp = []
    for name in pool:
        f = fns.get(name)
        if not f:
            comp.append((name, False, "缺函数"))
            continue
        ok_init = f["init_source"] == "measured"
        ok_be = f.get("backend") == "docker-cpuset"
        ok_t2 = all(o.get("t2_ms") for o in f["ops"])
        ok_rss = all((o.get("rss4_mb") or 0) > 0 for o in f["ops"])
        ok = ok_init and ok_be and ok_t2 and ok_rss
        comp.append((name, ok, f"init={f['init_source']} backend={f.get('backend')} "
                               f"t2={'✓' if ok_t2 else '✗'} rss={'✓' if ok_rss else '✗'}"))
    report["completeness"] = [{"name": n, "pass": ok, "detail": d} for n, ok, d in comp]

    # ---------- B/C/D + E/F/G per function ----------
    noise_cv, noise_sem, xsess, mono_viol = [], [], [], []
    loo_errs, env_errs = [], []
    for name in pool:
        f = fns.get(name)
        if not f:
            continue
        ops = sorted(f["ops"], key=lambda o: o["n"])
        fp = FunctionProfile(f)
        ent = {"ops": len(ops), "n_lo": ops[0]["n"], "n_hi": ops[-1]["n"]}

        # B. 噪声：per-rep CV（原始抖动）与 SEM=CV/√n（所报中位数估计量的不确定度）
        cvs, sems, worst, worst_sem = [], [], None, None
        for o in ops:
            r = raw.get((name, str(o["op"])), {})
            row = r.get(max(r)) if r else None
            if not row:
                continue
            lo_sig = max(o["t1_ms"], o["t4_ms"]) < 5.0     # 低信号：亚 5ms 计时噪声主导
            for k in ("t1_all", "t4_all"):
                vals = row.get(k) or []
                c = _cv(vals)
                if c is None:
                    continue
                sem = c / math.sqrt(len(vals))
                cvs.append((c, o["op"], lo_sig))
                sems.append((sem, o["op"], lo_sig))
                if worst is None or c > worst[1]:
                    worst = (o["op"], c, lo_sig)
                if worst_sem is None or sem > worst_sem[1]:
                    worst_sem = (o["op"], sem, lo_sig)
        ent["noise_cv_median"] = statistics.median([c for c, _, _ in cvs]) if cvs else None
        ent["noise_cv_max"] = worst[1] if worst else None
        ent["noise_cv_worst"] = {"op": worst[0], "cv": round(worst[1], 4),
                                 "low_sig": worst[2]} if worst else None
        ent["noise_sem_median"] = statistics.median([s for s, _, _ in sems]) if sems else None
        ent["noise_sem_max"] = worst_sem[1] if worst_sem else None
        ent["noise_sem_worst"] = {"op": worst_sem[0], "sem": round(worst_sem[1], 4),
                                  "low_sig": worst_sem[2]} if worst_sem else None
        noise_cv += [(c, name, op, ls) for c, op, ls in cvs]
        noise_sem += [(s, name, op, ls) for s, op, ls in sems]

        # C. 跨 session（同 name/op，session1 vs session2 t1）
        ds = []
        for key, sessions in raw.items():
            if key[0] != name or 1 not in sessions or 2 not in sessions:
                continue
            a, b = sessions[1]["t1_ms"], sessions[2]["t1_ms"]
            if a > 0:
                ds.append(abs(b - a) / a)
        ent["xsess_median"] = statistics.median(ds) if ds else None
        ent["xsess_max"] = max(ds) if ds else None
        xsess += ds

        # D. 核轴单调（容差 ±5%）
        viol = []
        for o in ops:
            if o["t2_ms"] and o["t1_ms"] < o["t2_ms"] * 0.95:
                viol.append((name, o["op"], "t1<t2"))
            if o["t2_ms"] and o["t4_ms"] > o["t2_ms"] * 1.05:
                viol.append((name, o["op"], "t4>t2"))
        ent["mono_viol"] = viol
        mono_viol += viol

        # E. n 轴 LOO（数值 n 且 >=3 点）
        numeric = all(o["op"].lstrip("-").isdigit() for o in ops)
        loo, lworst = [], None
        if numeric and len(ops) >= 3:
            for i in range(1, len(ops) - 1):
                sub = ops[:i] + ops[i + 1:]
                n = ops[i]["n"]
                for key in ("t1_ms", "t4_ms"):
                    pred = _ref_interp(sub, key, n)
                    e_ = abs(pred - ops[i][key]) / ops[i][key]
                    loo.append((e_, name, str(ops[i]["op"])))
                    if lworst is None or e_ > lworst[1]:
                        lworst = (str(ops[i]["op"]), e_)
        ent["loo_median"] = statistics.median([x[0] for x in loo]) if loo else None
        ent["loo_max"] = lworst[1] if lworst else None
        ent["loo_worst"] = {"op": lworst[0], "err": round(lworst[1], 4)} if lworst else None
        loo_errs += loo

        # F. env 路径：在 n_for_level 采样点的预测 vs 独立 log 插值参照
        #    并检查 env 采样点是否命中实测 op（命中则 env 不依赖 n 插值）
        env = []
        nhit = []
        levels = max(args.n_levels, 2)
        for lv in range(levels):
            w = lv / (levels - 1)
            n = math.exp(math.log(fp.n_lo) + w * (math.log(fp.n_hi) - math.log(fp.n_lo)))
            nhit.append(min(abs(math.log(n / o["n"])) for o in ops))
            for core in (1, 2, 4):
                pred = fp.t_service_ms(core, n)
                ref = _ref_interp(ops, "t1_ms", n) if core == 1 else (
                    _ref_interp(ops, "t4_ms", n) if core == 4 else _ref_interp(ops, "t2_ms", n))
                if ref and ref > 0:
                    env.append(abs(pred - ref) / ref)
        ent["env_median"] = statistics.median(env) if env else None
        ent["env_max"] = max(env) if env else None
        ent["n_hit_logdist"] = max(nhit) if nhit else None      # 0=精确命中实测点
        env_errs += env

        # G. alpha 拟合 vs 使用值
        used = ops[0].get("alpha_time", 1.0)
        ent["alpha_used"] = used
        if numeric and len(ops) >= 3:
            b, r2 = _slope([o["n"] for o in ops], [o["t1_ms"] for o in ops])
            ent["alpha_fit"] = round(b, 3) if b else None
            ent["alpha_fit_r2"] = round(r2, 4) if r2 is not None else None
            ent["alpha_abs"] = abs(b - used) if b else None
        else:
            ent["alpha_fit"] = None

        report["functions"][name] = ent

    # ---------- 汇总判定 ----------
    def stat(vals):
        return (statistics.median(vals) if vals else None, max(vals) if vals else None)

    nm = statistics.median([s for s, *_ in noise_sem]) if noise_sem else None
    # SEM max 仅统计非低信号点（亚 5ms 由计时噪声主导，不作 gate）
    hi_sem = [s for s, _, _, ls in noise_sem if not ls]
    nx = max(hi_sem) if hi_sem else None
    xm = statistics.median(xsess) if xsess else None
    xx = max(xsess) if xsess else None
    lm = statistics.median([v for v, *_ in loo_errs]) if loo_errs else None
    lx = max([v for v, *_ in loo_errs]) if loo_errs else None
    em, ex = stat(env_errs)
    nhit = max([report["functions"][n]["n_hit_logdist"] for n in pool
                if report["functions"].get(n) and report["functions"][n].get("n_hit_logdist") is not None],
               default=None)
    # 门禁：只收"当前设计实际依赖"的量。n 插值误差(LOO) 仅在 env 不命中实测点时才影响，故作诊断量。
    # 噪声用 SEM=CV/√n（所报中位数的不确定度；多线程 xfb 的 per-rep CV 大但估计量仍稳）。
    checks = [
        ("噪声 SEM median", nm, *GATES["noise_sem_median"]),
        ("噪声 SEM max*", nx, *GATES["noise_sem_max"]),
        ("跨session median", xm, *GATES["xsess_median"]),
        ("跨session max", xx, *GATES["xsess_max"]),
        ("env n采样命中(logdist)", nhit, 0.02, 0.05),
        ("env路径 median", em, *GATES["env_median"]),
        ("env路径 max", ex, *GATES["env_max"]),
    ]
    n_fail = sum(1 for _, v, w, f_ in checks if v is not None and v > f_)
    n_warn = sum(1 for _, v, w, f_ in checks if v is not None and w < v <= f_)

    print("标定质量评估  n_levels=%d  池=%d 函数   (* SEM max 已排除亚 5ms 低信号点)" % (
        args.n_levels, len(pool)))
    print(f"{'检查项':<22}{'值':>12}{'warn':>8}{'fail':>8}  判定")
    for label, v, w, f_ in checks:
        if "logdist" in label:
            vs = f"{v:8.4f}" if v is not None else "   n/a"
        else:
            vs = f"{v*100:6.2f}%" if v is not None else "   n/a"
        print(f"{label:<22}{vs:>12}{w*100:>7.0f}%{f_*100:>7.0f}%  {_verdict(v, w, f_)}")
    # 诊断量（不进门禁）
    dlm = f"{lm*100:.2f}%" if lm is not None else "n/a"
    dlx = f"{lx*100:.1f}%" if lx is not None else "n/a"
    dcvs = [c for c, _, _, ls in noise_cv if not ls]
    dcv = f"{max(dcvs)*100:.1f}%" if dcvs else "n/a"
    print(f"  [诊断] n轴 LOO 插值 median={dlm} max={dlx}（env 命中实测点时不生效）")
    print(f"  [诊断] per-rep CV max*={dcv}（多线程 xfb 原始抖动；估计量不确定度见 SEM）")

    # 定位离群点
    for (s, name, op, ls) in noise_sem:
        if s > GATES["noise_sem_max"][1]:
            tag = "（低信号，忽略）" if ls else "← 需重测"
            report["findings"].append(f"噪声 SEM 离群 {name}/{op} = {s*100:.1f}% {tag}")
    for (v, name, op) in loo_errs:
        if v > GATES["loo_max"][1]:
            report["findings"].append(
                f"[诊断] n轴 LOO 离群 {name}/{op} = {v*100:.1f}%（若 env 命中实测点则不生效）")
    # env 路径离群
    for name in pool:
        e = report["functions"].get(name)
        if e and e.get("env_max") is not None and e["env_max"] > GATES["env_max"][1]:
            report["findings"].append(f"env 路径偏差 {name} max={e['env_max']*100:.1f}%")
    print(f"\n完整性: {sum(1 for c in report['completeness'] if c['pass'])}/{len(pool)} 通过"
          f" | 核轴非单调: {len(mono_viol)} 处")
    for n, ok, d in comp:
        if not ok:
            print(f"  ✗ {n}: {d}")

    print("\n  per-function")
    print(f"  {'name':<26}{'ops':>4}  {'nLo~nHi':<18}{'SEM':>7}{'xsess':>8}"
          f"{'LOO':>8}{'env':>7}{'nhit':>7}{'αfit/used':>12}")
    for name in pool:
        e = report["functions"].get(name)
        if not e:
            continue

        def fmt(v):
            return f"{v*100:5.1f}%" if v is not None else "  n/a"

        af = e.get("alpha_fit")
        astr = f"{af:.2f}/{e['alpha_used']:.1f}" if af is not None else f"-/{e['alpha_used']:.1f}"
        rng = f"{int(e['n_lo'])}~{int(e['n_hi'])}"
        nh = e.get("n_hit_logdist")
        nhs = f"{nh:.3f}" if nh is not None else "n/a"
        print(f"  {name:<26}{e['ops']:>4}  {rng:<18}{fmt(e['noise_sem_median'])}"
              f"{fmt(e['xsess_median']):>8}{fmt(e['loo_median']):>8}"
              f"{fmt(e['env_median']):>7}{nhs:>7}{astr:>12}")

    # 潜在模型形态风险（interior 双重缩放）
    for name in pool:
        e = report["functions"].get(name)
        if e and e.get("alpha_fit") is not None and e.get("alpha_abs") is not None \
                and e["alpha_abs"] > GATES["alpha_abs"][0]:
            report["findings"].append(
                f"{name}: alpha_time={e['alpha_used']:.2f} 未标定（实测斜率 {e['alpha_fit']:.2f}，"
                f"差 {e['alpha_abs']:.2f}）→ 仅影响外推 n∉[{int(e['n_lo'])},{int(e['n_hi'])}]")
    if mono_viol:
        report["findings"].append(f"核轴非单调 {len(mono_viol)} 处: {mono_viol[:4]}")

    report["summary"] = {"fail": n_fail, "warn": n_warn, "mono_viol": len(mono_viol)}
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print(f"\n结论: FAIL={n_fail} WARN={n_warn} → "
          f"{'不合格，需补测/修模型' if n_fail else ('可用（有警告）' if n_warn else '合格')}")
    print(f"报告: {args.json}")
    for fd in report["findings"]:
        print(f"  ! {fd}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
