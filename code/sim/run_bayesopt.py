"""BayesOpt 强基线：在线黑盒优化（GP + Expected Improvement）。

任务与 `run_supply.py` 完全一致：每条工作流在给定到达率 λ 与端到端 SLO 下，
为每步选核数 c∈{1,2,4}（副本数按"最小可行"导出），最小化 provisioned 成本 Σ r·c。

对照（同协议）：
  oracle   ：全空间暴力最优（上界）
  ours     ：HPOG 静态预测裁剪（0 探测）
  bayesopt ：GP-EI 在线搜索，预算 = 若干次"执行探测"（每次探测 = 跑一次该配置）
  uniform / provider default（全 1 核）

指标：成本 + 相对 oracle 的 regret + 达到 oracle 的比例 + 需要的探测次数。

跑：docker run --rm --network none -v <ROOT>:/work -w /work sc-probe:base \
      python system/sim/run_bayesopt.py
"""
import itertools
import json
import os
import statistics as st
import sys
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as Ck
from sklearn.gaussian_process.kernels import Matern
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_supply as S  # noqa: E402  复用 WORKFLOWS / erlang_c / 数据加载

LEVELS = [1, 2, 4]
BUDGETS = [3, 5, 10, 20]
SEEDS = 3
PENALTY = 1e6


RMAX = 8


def step_lat_cost(t, c, lam, r):
    s = t[c] / 1000.0
    a = lam * s
    if a >= r:
        return None
    wq = S.erlang_c(r, a) * s / (r * (1 - a / r))
    return (wq + s) * 1000.0, r * c


def evaluate_full(ts, lam, L, cores):
    """给定每步核数：在延迟约束下选取最小成本的副本数（贪心抬最慢步的副本）。
    返回 (cost, e2e_latency)，不可行返回 None。"""
    rs = []
    for t, c in zip(ts, cores):
        a = lam * t[c] / 1000.0
        r = 1
        while a >= r and r < RMAX:
            r += 1
        if a >= r:
            return None
        rs.append(r)

    def total():
        lat = cost = 0.0
        for t, c, r in zip(ts, cores, rs):
            v = step_lat_cost(t, c, lam, r)
            if v is None:
                return None
            lat += v[0]; cost += v[1]
        return cost, lat

    cur = total()
    if cur is None:
        return None
    cost, lat = cur
    while lat > L:
        best = None
        for i, (t, c, r) in enumerate(zip(ts, cores, rs)):
            if r >= RMAX:
                continue
            v0 = step_lat_cost(t, c, lam, r)
            v1 = step_lat_cost(t, c, lam, r + 1)
            if v0 is None or v1 is None:
                continue
            gain = v0[0] - v1[0]
            if best is None or gain > best[0]:
                best = (gain, i)
        if best is None:
            return None
        rs[best[1]] += 1
        cur = total()
        if cur is None:
            return None
        cost, lat = cur
    return cost, lat


def objective(ts, lam, L, cores):
    v = evaluate_full(ts, lam, L, cores)
    return PENALTY if v is None else float(v[0])


def ours_probe(ts, lam, L, pred):
    """静态裁剪；无解时按 t@1 从大到小逐个探测被判"不缩放"的步。返回 (解值, 探测次数)。"""
    allowed = [LEVELS if p else [1] for p in pred]

    def best(al):
        return min(objective(ts, lam, L, c) for c in itertools.product(*al))

    v = best(allowed)
    if v < PENALTY:
        return v, 0
    probes = 0
    for i in sorted([i for i, p in enumerate(pred) if not p], key=lambda i: -ts[i][1]):
        allowed[i] = LEVELS
        probes += 1
        v = best(allowed)
        if v < PENALTY:
            return v, probes
    return v, probes


def all_configs(k):
    return list(itertools.product(LEVELS, repeat=k))


def bayes_opt(ts, lam, L, k, budget, seed):
    """GP-EI 最小化（离散网格 {1,2,4}^k）。返回 (最优目标值, 消耗探测次数)。"""
    rng = np.random.RandomState(seed)
    cfgs = all_configs(k)
    Xg = np.array([[LEVELS.index(v) / 2.0 for v in c] for c in cfgs])
    f = lambda c: objective(ts, lam, L, c)
    X, y = [], []
    n_init = min(3, budget, len(cfgs))
    for idx in rng.choice(len(cfgs), size=n_init, replace=False):
        X.append(Xg[idx]); y.append(f(cfgs[idx]) + rng.normal(0, 1e-3))
    while len(X) < min(budget, len(cfgs)):
        gp = GaussianProcessRegressor(kernel=Ck(1.0) * Matern(nu=2.5),
                                      normalize_y=True, alpha=1e-6, random_state=seed)
        gp.fit(np.array(X), np.array(y))
        mu, sd = gp.predict(Xg, return_std=True)
        best = min(y)
        sd = np.maximum(sd, 1e-9)
        z = (best - mu) / sd
        ei = (best - mu) * norm.cdf(z) + sd * norm.pdf(z)
        # 只在实际目标值上取最优（探测 = 真实评估）
        nxt = int(np.argmax(ei))
        X.append(Xg[nxt]); y.append(f(cfgs[nxt]) + rng.normal(0, 1e-3))
    # 返回真实最优（去掉噪声）
    best_val = min(f(cfgs[i]) for i in range(len(cfgs))
                   if any(np.allclose(X[j], Xg[i]) for j in range(len(X))))
    return best_val, len(X)


def main():
    raw = {r["name"]: r for r in json.load(open(S.CORES))}
    cases = []
    for wname, steps in S.WORKFLOWS.items():
        ts = [{c: raw[n][f"t{c}"] for c in S.CPUS} for n, _ in steps]
        pred = [S.LOO.get(n, {}).get(str(nn), 0) for n, nn in steps]
        k = len(ts)
        for lam in (20, 50, 100, 200):
            lat_min = S.min_latency(ts, lam)
            if lat_min is None:
                continue
            for alpha in (1.05, 1.5, 3.0):
                L = lat_min * alpha
                cases.append((wname, ts, pred, k, lam, L))

    print(f"BayesOpt（GP-EI）— {len(cases)} 个 (工作流,λ,SLO) 组合，动作 = 每步核数 c∈{1,2,4}\n")
    summary = {}
    rows = []
    for (wname, ts, pred, k, lam, L) in cases:
        cfgs = all_configs(k)
        vals = [(objective(ts, lam, L, c), c) for c in cfgs]
        orc = min(v for v, _ in vals)
        uni = min(objective(ts, lam, L, tuple([c] * k)) for c in LEVELS)
        prov = objective(ts, lam, L, tuple([1] * k))       # provider default 全 1 核
        # ours：预测裁剪（不缩放步只许 c=1）
        allowed = [LEVELS if p else [1] for p in pred]
        ours = min(objective(ts, lam, L, c) for c in itertools.product(*allowed))
        ours_pv, ours_np = ours_probe(ts, lam, L, pred)
        row = {"workflow": wname, "lam": lam, "L": round(L, 1), "k": k,
               "oracle": orc, "uniform": uni, "provider_default": prov, "ours": ours,
               "ours_probe": ours_pv, "probes": ours_np}
        for B in BUDGETS:
            bv = [bayes_opt(ts, lam, L, k, B, seed=s)[0] for s in range(SEEDS)]
            row[f"bo_{B}"] = st.median(bv)
            row[f"bo_{B}_hit"] = sum(1 for v in bv if abs(v - orc) < 1e-9) / len(bv)
        rows.append(row)
        summary.setdefault(wname, []).append(row)

    n = len(rows)

    def stats(key):
        vals = [r[key] for r in rows]
        feas = [v for v in vals if v < PENALTY]
        feas_rate = len(feas) / n
        exact = sum(1 for r in rows if abs(r[key] - r["oracle"]) < 1e-9)
        both = [(r[key], r["oracle"]) for r in rows
                if r[key] < PENALTY and r["oracle"] < PENALTY]
        ratio = (sum(a / b for a, b in both) / len(both)) if both else float("nan")
        return feas_rate, ratio, exact

    print(f"{'方法':22} {'探测':>4} {'满足SLO':>8} {'平均成本比':>10} {'命中oracle':>10}")
    tot_probe = sum(r["probes"] for r in rows)
    for tag, key, probes, extra in [
            ("oracle（上界）", "oracle", "0", ""),
            ("ours（静态）", "ours", "0", ""),
            ("ours+探测兜底", "ours_probe", f"{tot_probe/n:.1f}",
             f"  ← 仅无解时探测，共 {tot_probe} 次"),
            ("provider default", "provider_default", "0", ""),
            ("uniform(最优单一)", "uniform", "0", "")]:
        fr, rat, ex = stats(key)
        print(f"{tag:22} {probes:>4} {fr*100:7.1f}% {rat:10.3f} {ex:>7}/{n}{extra}")
    for B in BUDGETS:
        fr, rat, ex = stats(f"bo_{B}")
        print(f"{'BayesOpt (budget=%2d)' % B:22} {B:>4} {fr*100:7.1f}% {rat:10.3f} {ex:>7}/{n}")
    print("\n注：'探测' = 在线执行次数；'满足SLO' = 33 个组合里达标比例；"
          "\n    '平均成本比' = 在共同可行子集上 cost/oracle（越低越好）；命中oracle = 成本=上界。")

    out = os.path.join(S.OUTDIR, "bayesopt_result.json")
    os.makedirs(S.OUTDIR, exist_ok=True)
    json.dump({"rows": rows, "budgets": BUDGETS}, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"\n写盘: {out}")


if __name__ == "__main__":
    main()
