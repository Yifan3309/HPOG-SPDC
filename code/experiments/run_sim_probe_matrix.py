"""R1：受控探测矩阵（仿真）。

目的：把"探测的净收益"从"仿真 reward 掉了"里拆出来。

仿真 reward 的口径（code/faasenv/env.py）：
    reward = 0.35*lat + 0.25*cost + 0.10*sla + 0.30*avail
             - SWITCH_PENALTY(0.05) - ADAPTATION_PENALTY(0.05) - PROBE_PENALTY(0.01)*probes
其中 switch/adapt 是策略相关、probe 罚价是探测次数相关。历史口径下
"探测越多 reward 越低"主要是 0.01/探测 的固定罚价造成的，不能直接当科学结论。
本脚本逐步重算 quality（四个分量加权和），于是
    q0 = reward_per_step + probe_penalty_per_step        （探测价格=0 时的净 reward）
    other_penalty = quality - reward - probe_penalty      （switch + adapt 罚价）
由此得到每策略的 **break-even 探测价**
    lambda* = (q0_policy - q0_history) / probes_per_window
即：探测价格高于 lambda* 时，该策略相对 history 不划算。

评估网格：functions x patterns x episode seeds，每 episode N_STEPS 窗。
每 episode 一行记录（含 quality/罚价分解），输出：
    results/sim/probe_matrix_rows.json      逐 episode 行
    results/sim/probe_matrix_summary.json    聚合 + break-even

自检：--verify 会把固定策略的聚合值与冻结的 results/eval/gate_try1.json 逐项比对。

必须跑在 .venv-gate（gymnasium + numpy<2）：
    python3 code/experiments/run_sim_probe_matrix.py --verify
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(CODE, ".."))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402

from faasenv.env import (ADAPTATION_PENALTY, PROBE_PENALTY,  # noqa: E402
                         REWARD_WEIGHTS, SWITCH_PENALTY)
from faasenv.gym_adapter import MaskedEnv  # noqa: E402
from faasenv.profiles import REPRESENTATIVE_POOL, load_profiles  # noqa: E402
from faasenv.residual_adapter import BiasedPrior  # noqa: E402
from faasenv.service_model import FunctionProfile  # noqa: E402
from faasenv.static_prior import StaticPrior  # noqa: E402
from policies import (GreedyPolicy, OraclePolicy, RandomPolicy,  # noqa: E402
                      StaticPolicy)
from policies.bo_policy import BOPolicy  # noqa: E402
from policies.correct_probe import OrderProbePolicy, SPDCPolicy  # noqa: E402
from policies.prior_policy import PriorPolicy  # noqa: E402
from policies.rule_probe import RuleProbePolicy  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "sim")
GATE = os.path.join(ROOT, "results", "eval", "gate_try1.json")

SCENARIOS = {
    "std": {"bias": (1.0, 1.0, 1.0), "r4": False},
    "bias": {"bias": (0.5, 1.0, 0.5), "r4": False},
    "r4": {"bias": (1.0, 1.0, 1.0), "r4": True},
}


def _r4_kw(r4):
    """与 run_rl_residual._r4_kw 一致：配额掉档（R4）情景。"""
    if not r4:
        return {}
    return {"mem_cap_at_step": 32, "mem_cap_mb": 512, "max_consec_fail": 3}


def _quality(info):
    """逐步重算 quality（不含任何罚价）。"""
    w = REWARD_WEIGHTS
    return (w["latency"] * float(info["latency_score"])
            + w["cost"] * float(info["cost_score"])
            + w["sla"] * float(info["sla_score"])
            + w["availability"] * float(info["availability_score"]))


def _episode(policy, fp, pattern, seed, prior, noise, r4):
    """跑一个 episode，返回一行记录。

    policy: act_fn(obs, info, env) -> action，实例化语义与 run_gate 完全一致
    （per-step 新建：greedy/prior_only/rule/random；per-episode 缓存：
    history/trigger/order/bo），以保证与冻结数字逐位可比。
    """
    menv = MaskedEnv(fp, variant="static_n", seed=0, fixed_pattern=pattern,
                     episode_seed=seed, noise=noise, **_r4_kw(r4))
    obs, _ = menv.reset()
    inner = menv._env
    total = 0.0
    quality = 0.0
    probe_pen = 0.0
    probes = 0
    lats, succs, colds, costs = [], [], [], []
    done = False
    term = False
    while not done:
        act = policy(obs, inner.peek(), inner)
        obs, r, term, trunc, info = menv.step(act)
        total += float(r)
        quality += _quality(info)
        probe_pen += float(info.get("probe_penalty") or 0.0)
        probes += int(info.get("n_probes_step") or 0)
        lats.append(float(info["mean_latency_ms"]))
        succs.append(float(info["success_rate"]))
        colds.append(float(info["cold_rate"]))
        costs.append(float(info["cost_usd"]))
        done = term or trunc
    n = max(len(lats), 1)
    return {
        "reward_total": round(total, 6),
        "reward_per_step": round(total / n, 6),
        "quality_per_step": round(quality / n, 6),
        "probe_penalty_per_step": round(probe_pen / n, 6),
        "other_penalty_per_step": round((quality - total - probe_pen) / n, 6),
        "probes": probes,
        "probes_per_window": round(probes / n, 4),
        "latency": round(float(np.mean(lats)), 3),
        "success": round(float(np.mean(succs)), 4),
        "cold": round(float(np.mean(colds)), 4),
        "cost": round(float(np.sum(costs)), 8),
        "steps": n,
        "terminated": bool(term),
    }


# ---------------------------------------------------------------- policies
def make_factories(prior):
    """返回 {name: act_fn(obs, info, env)}；实例化语义与 run_gate 一致。

    run_gate 里 greedy/prior_only/rule_probe/random 是 **每步新建**，
    history/trigger/order/bo 是 **按 episode 缓存**（挂在 env 上）。
    """
    def cached(factory, attr):
        def _act(obs, info, env):
            pol = getattr(env, attr, None)
            if pol is None:
                pol = factory(env)
                setattr(env, attr, pol)
            return pol.act(obs, info)
        return _act

    def history(inner):
        return SPDCPolicy(prior, inner, budget=0)

    def trigger(inner):
        return SPDCPolicy(prior, inner, budget=2)

    def rule(b):
        return lambda obs, info, env: RuleProbePolicy(
            prior, env, budget=b).act(obs, info)

    def order(kind, b):
        attr = {"prior": "_po_pol", "n_only": "_no_pol",
                "random": "_ro_pol"}[kind]
        return cached(lambda env: OrderProbePolicy(
            prior, env, budget=b, order=kind), attr)

    def bo(b):
        def _act(obs, info, env):
            pol = getattr(env, "_bo_policy", None)
            if pol is None or getattr(pol, "budget", None) != max(
                    1, min(b, env.space.n_actions)):
                pol = BOPolicy(env, budget=b, seed=0)
                env._bo_policy = pol
            return pol.act(obs, info)
        return _act

    def provider(obs, info, env):
        return StaticPolicy(env.space.get_action_id(1, 256, 60)).act(obs)

    def greedy(obs, info, env):
        return GreedyPolicy(env).act(obs, info)

    def prior_only(obs, info, env):
        return PriorPolicy(prior, env).act(obs, info)

    def random(obs, info, env):
        return RandomPolicy(env.space.n_actions, seed=0).act(obs)

    def oracle(obs, info, env):
        return OraclePolicy(env).act(obs, info)

    return {"history": cached(history, "_hist_pol"),
            "trigger": cached(trigger, "_spdc_pol"),
            "rule": rule,
            "order": order,
            "bo": bo,
            "provider": provider,
            "greedy": greedy,
            "prior_only": prior_only,
            "random": random,
            "oracle": oracle}


# ---------------------------------------------------------------- aggregation
def _agg(rows):
    keys = ("reward_per_step", "quality_per_step", "probe_penalty_per_step",
            "other_penalty_per_step", "probes_per_window", "latency",
            "success", "cold", "cost")
    out = {k: round(float(np.mean([r[k] for r in rows])), 6) for k in keys}
    out["probes_per_ep"] = round(float(np.mean([r["probes"] for r in rows])), 2)
    out["terminated_rate"] = round(
        float(np.mean([1.0 if r["terminated"] else 0.0 for r in rows])), 4)
    out["n_episodes"] = len(rows)
    out["q0"] = round(out["reward_per_step"] + out["probe_penalty_per_step"], 6)
    return out


def _break_even(agg, ref):
    """lambda* = (q0_policy - q0_ref) / probes_per_window。"""
    pw = agg["probes_per_window"]
    if pw <= 0:
        return None
    return round((agg["q0"] - ref["q0"]) / pw, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", nargs="*", default=list(REPRESENTATIVE_POOL))
    ap.add_argument("--patterns", nargs="*",
                    default=["sine", "spike", "decay", "random"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--budgets", nargs="*", type=int, default=[0, 1, 2, 4, 8])
    ap.add_argument("--noise", default="median")
    ap.add_argument("--scenarios", nargs="*", default=["std"])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--verify", action="store_true",
                    help="与冻结的 results/eval/gate_try1.json 逐项比对")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    all_prof = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    functions = [f for f in args.functions if f in all_prof]
    base_prior = StaticPrior.fit(exclude=set(functions))
    fac = make_factories(base_prior)

    # 策略表：(policy_id, family, budget, factory, 情景适用)
    plan = []
    for scen in args.scenarios:
        b_t1, b_multi, b_rss = SCENARIOS[scen]["bias"]
        r4 = SCENARIOS[scen]["r4"]
        prior = (BiasedPrior(base_prior, b_t1, b_multi, b_rss)
                 if (b_t1, b_multi, b_rss) != (1.0, 1.0, 1.0) else base_prior)
        f = make_factories(prior)
        plan.append((scen, "history", "history", 0, f["history"]))
        plan.append((scen, "trigger", "spdc", 2, f["trigger"]))
        plan.append((scen, "provider_default", "static", 0, f["provider"]))
        plan.append((scen, "greedy", "greedy", 0, f["greedy"]))
        plan.append((scen, "prior_only", "prior", 0, f["prior_only"]))
        plan.append((scen, "random", "random", 0, f["random"]))
        plan.append((scen, "oracle", "oracle", 48, f["oracle"]))
        for b in args.budgets:
            plan.append((scen, f"rule_probe_b{b}", "rule", b, f["rule"](b)))
            plan.append((scen, f"bo_online_b{b}", "bo", b, f["bo"](b)))
            plan.append((scen, f"prior_order_b{b}", "order", b, f["order"]("prior", b)))
            plan.append((scen, f"n_order_b{b}", "order", b, f["order"]("n_only", b)))
            plan.append((scen, f"random_order_b{b}", "order", b, f["order"]("random", b)))

    rows = []
    t_start = time.time()
    for scen, pid, family, budget, factory in plan:
        t0 = time.time()
        for name in functions:
            fp = all_prof[name]
            for pat in args.patterns:
                for sd in args.seeds:
                    rec = _episode(factory, fp, pat, sd, base_prior,
                                   args.noise, SCENARIOS[scen]["r4"])
                    rec.update({"policy": pid, "family": family,
                                "budget": budget, "scenario": scen,
                                "function": name, "pattern": pat, "seed": sd})
                    rows.append(rec)
        print(f"  [{scen:5s}] {pid:18s} budget={budget:<3d} "
              f"eps={len(rows):5d} ({time.time() - t0:.0f}s)", flush=True)

    meta = {
        "functions": functions, "patterns": args.patterns, "seeds": args.seeds,
        "budgets": args.budgets, "noise": args.noise, "scenarios": args.scenarios,
        "variant": "static_n", "n_steps": 64,
        "reward_weights": REWARD_WEIGHTS,
        "penalties": {"switch": SWITCH_PENALTY, "adaptation": ADAPTATION_PENALTY,
                      "probe": PROBE_PENALTY},
        "note": "quality 由 step_info 的四个分量逐步重算；q0 = reward + probe罚价；"
                "other_penalty = quality - reward - probe罚价（switch+adapt）。",
        "generated_by": "code/experiments/run_sim_probe_matrix.py",
    }

    by_policy, by_function, break_even = {}, {}, {}
    for scen in args.scenarios:
        srows = [r for r in rows if r["scenario"] == scen]
        ref = _agg([r for r in srows if r["policy"] == "history"])
        for pid in dict.fromkeys(r["policy"] for r in srows):
            pr = [r for r in srows if r["policy"] == pid]
            agg = _agg(pr)
            agg["break_even_price"] = _break_even(agg, ref)
            agg["family"] = pr[0]["family"]
            agg["budget"] = pr[0]["budget"]
            by_policy[f"{scen}/{pid}"] = agg
        for pid in dict.fromkeys(r["policy"] for r in srows):
            for fn in functions:
                fr = [r for r in srows if r["policy"] == pid and r["function"] == fn]
                if not fr:
                    continue
                agg = _agg(fr)
                agg["break_even_price"] = _break_even(agg, ref)
                by_function[f"{scen}/{pid}/{fn}"] = agg
        for pid in ("trigger", "rule_probe_b4", "bo_online_b8", "oracle"):
            agg = by_policy.get(f"{scen}/{pid}")
            if agg:
                break_even[f"{scen}/{pid}"] = agg["break_even_price"]

    summary = {"meta": meta, "by_policy": by_policy, "by_function": by_function,
               "break_even": break_even}
    rows_path = os.path.join(args.out_dir, "probe_matrix_rows.json")
    sum_path = os.path.join(args.out_dir, "probe_matrix_summary.json")
    with open(rows_path, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwrote {rows_path} ({len(rows)} rows)")
    print(f"wrote {sum_path}")
    print(f"total {time.time() - t_start:.0f}s")

    if args.verify:
        _verify(by_policy)


def _verify(by_policy):
    """与冻结的 gate_try1.json 逐项比对固定策略。"""
    if not os.path.exists(GATE):
        print("[verify] gate_try1.json 不存在，跳过")
        return
    gate = json.load(open(GATE))
    gb = gate["baselines"]
    # policy_id -> gate_try1 baseline key
    pairs = [("provider_default", "provider_default"), ("greedy", "greedy"),
             ("prior_only", "prior_only"), ("random", "random"),
             ("oracle", "greedy_full"), ("history", "history_correct"),
             ("trigger", "correct_probe"), ("rule_probe_b4", "rule_probe"),
             ("bo_online_b8", "bo_online"), ("prior_order_b4", "prior_order"),
             ("n_order_b4", "n_order"), ("random_order_b4", "random_order")]
    tol = 1e-3
    bad = 0
    print("\n[verify] policy            field        new          gate_try1    diff")
    for pid, gk in pairs:
        new = by_policy.get(f"std/{pid}")
        if new is None:
            print(f"[verify] 缺少 {pid}")
            bad += 1
            continue
        g = gb[gk]
        n_ep_g = g.get("n_episodes") or 60
        for field, gfield, scale in (("reward_per_step", "reward_per_step", 1.0),
                                     ("probes_per_ep", "probes", 1.0),
                                     ("success", "success", 1.0),
                                     ("cost", "cost", 1.0 / n_ep_g)):
            nv = new[field]
            gv = g[gfield] * scale
            diff = abs(nv - gv)
            flag = "" if diff <= tol else "   <-- MISMATCH"
            if diff > tol:
                bad += 1
            print(f"[verify] {pid:17s} {field:13s} {nv:12.6f} {gv:12.6f} "
                  f"{diff:10.6f}{flag}")
    print(f"\n[verify] {'PASS' if bad == 0 else 'FAIL (' + str(bad) + ' mismatches)'}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
