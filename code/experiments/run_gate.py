"""Try-1 Gate：静态(HPOG)/工作点(n) 的决策层消融（干净、无泄漏、可识别）。

state：static=HPOG 子集A(scalar+ops+scale+inter,31) ⊕ n(log) ⊕ load ⊕ hist ⊕ cfg。
变体（见 faasenv/gym_adapter.py）：load_only / static_only / n_only / static_n。
基线：random / provider_default / greedy / greedy_full（48 档单步枚举，经 env.probe 计费）/
bo_online（GP-EI，输入仅 (n,lam)，每步预算 BO_BUDGET，探测计费）。
判据：static_n > best single；并报 static_only−load_only、n_only−load_only。

训练：PPO（SB3）在多函数 env 上，**多训练 seed** 聚合成 mean±std；评估：固定网格。
**dynamic data-flow 本期不实现**（无 trace 数据）→ 只支持 static/n 结论。

**必须跑在 .venv-gate**（gymnasium/SB3/torch + numpy<2）：
    make gate                 # 全量（默认 100k×2 train seed）
    make gate QUICK=1         # 冒烟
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
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from faasenv import CONFIG  # noqa: E402
from faasenv.gym_adapter import BASELINE_VARIANTS, VARIANTS, MaskedEnv, MultiFunctionEnv  # noqa: E402
from faasenv.profiles import REPRESENTATIVE_POOL, load_profiles  # noqa: E402
from faasenv.service_model import FunctionProfile  # noqa: E402
from faasenv.static_prior import StaticPrior  # noqa: E402
from policies import GreedyPolicy, OraclePolicy, RandomPolicy, StaticPolicy  # noqa: E402
from policies.bo_policy import BOPolicy  # noqa: E402
from policies.correct_probe import OrderProbePolicy, SPDCPolicy  # noqa: E402
from policies.prior_policy import PriorPolicy  # noqa: E402
from policies.ppo_policy import PPOPolicy  # noqa: E402
from policies.rule_probe import RuleProbePolicy  # noqa: E402
OUT = os.path.join(ROOT, "results", "eval", "gate_try1.json")


def _episode_metrics(step_infos, terminated):
    if not step_infos:
        return dict(reward_per_step=0.0, total_reward=0.0, latency=0.0,
                    success=0.0, cold=0.0, cost=0.0, probes=0, steps=0, terminated=terminated)
    n = len(step_infos)
    total = float(np.sum([x["reward"] for x in step_infos]))
    return dict(
        reward_per_step=round(total / n, 5),      # 关键：按步归一，避免"早终止=更好"
        total_reward=round(total, 5),
        latency=round(float(np.mean([x["mean_latency_ms"] for x in step_infos])), 3),
        success=round(float(np.mean([x["success_rate"] for x in step_infos])), 4),
        cold=round(float(np.mean([x["cold_rate"] for x in step_infos])), 4),
        cost=round(float(np.sum([x["cost_usd"] for x in step_infos])), 8),
        probes=int(np.sum([x.get("n_probes_step", 0) for x in step_infos])),
        steps=n, terminated=bool(terminated),
    )


def eval_policy(profiles, functions, patterns, seeds, variant, act_fn, noise="median"):
    """在固定网格上逐 episode 评估；act_fn(obs, info, inner_env) -> action。"""
    eps = []
    for name in functions:
        fp = profiles[name]
        for pat in patterns:
            for sd in seeds:
                menv = MaskedEnv(fp, variant=variant, seed=0,
                                 fixed_pattern=pat, episode_seed=sd, noise=noise)
                obs, info = menv.reset()
                inner = menv._env
                trace, done, term = [], False, False
                while not done:
                    a = act_fn(obs, inner.peek(), inner)
                    obs, r, term, trunc, step_info = menv.step(a)
                    trace.append(step_info)
                    done = term or trunc
                eps.append(_episode_metrics(trace, term))
    return dict(
        reward_per_step=round(float(np.mean([e["reward_per_step"] for e in eps])), 5),
        latency=round(float(np.mean([e["latency"] for e in eps])), 3),
        success=round(float(np.mean([e["success"] for e in eps])), 4),
        cold=round(float(np.mean([e["cold"] for e in eps])), 4),
        cost=round(float(np.sum([e["cost"] for e in eps])), 6),
        probes=round(float(np.mean([e["probes"] for e in eps])), 2),
        terminated_rate=round(float(np.mean([1.0 if e["terminated"] else 0.0 for e in eps])), 4),
        n_episodes=len(eps),
    )


def _agg(ms):
    """把多个训练 seed 的指标聚合成 mean±std。"""
    keys = ["reward_per_step", "latency", "success", "cold", "cost", "terminated_rate"]
    out = {}
    for k in keys:
        xs = [m[k] for m in ms]
        out[k] = round(float(np.mean(xs)), 5)
        out[k + "_std"] = round(float(np.std(xs)), 5)
    out["n_train_seeds"] = len(ms)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS.keys()))
    ap.add_argument("--functions", nargs="*", default=list(REPRESENTATIVE_POOL))
    ap.add_argument("--patterns", nargs="*", default=["sine", "spike", "decay", "random"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2], help="评估 episode seed")
    ap.add_argument("--train-seeds", nargs="*", type=int, default=[0, 1], help="训练 seed（聚合 mean±std）")
    ap.add_argument("--timesteps", type=int, default=int(os.environ.get("TIMESTEPS", "100000")))
    ap.add_argument("--n-levels", type=int, default=3)
    ap.add_argument("--n-envs", type=int, default=int(os.environ.get("N_ENVS", "8")),
                    help="DummyVecEnv 并行 env 数（摊薄 torch 每步开销；评估不受影响）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--bo-budget", type=int, default=int(os.environ.get("BO_BUDGET", "8")),
                    help="online BO 每步探测预算")
    ap.add_argument("--noise", default=os.environ.get("NOISE", "median"),
                    choices=["none", "median", "worst"], help="仿真噪声档")
    ap.add_argument("--rule-budget", type=int, default=int(os.environ.get("RULE_BUDGET", "4")),
                    help="rule_probe 每步探测预算")
    ap.add_argument("--spdc-budget", type=int, default=int(os.environ.get("SPDC_BUDGET", "2")),
                    help="SPDC 触发时的探测预算")
    ap.add_argument("--probe-curve", action="store_true",
                    help="额外扫探测预算，写 results/eval/probe_curve.json")
    ap.add_argument("--curve-budgets", nargs="*", type=int, default=[0, 1, 2, 4, 8],
                    help="探测预算扫描点（默认 [0,1,2,4,8]，去掉 b=16 以省时）")
    ap.add_argument("--quick", action="store_true", help="冒烟：1 函数、1 训练 seed、5000 步")
    ap.add_argument("--skip-train", action="store_true",
                    help="复用已有 --out 里的 variants，仅重算基线（省训练时间）")
    a = ap.parse_args()
    if a.quick:
        a.functions = a.functions[:1]
        a.patterns = ["sine"]
        a.seeds = [0]
        a.train_seeds = [0]
        a.timesteps = 5000

    all_prof = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    functions = [n for n in a.functions if n in all_prof]
    pool = list(all_prof.values())          # 训练池 = 契约内全部函数

    print(f"gate: variants={a.variants} functions={functions} patterns={a.patterns} "
          f"eval_seeds={a.seeds} train_seeds={a.train_seeds} timesteps={a.timesteps} n_envs={a.n_envs} noise={a.noise}")

    results = {"functions": functions, "patterns": a.patterns, "seeds": a.seeds,
               "train_seeds": a.train_seeds, "timesteps": a.timesteps, "n_envs": a.n_envs,
               "noise": a.noise,
               "bo_budget": a.bo_budget, "rule_budget": a.rule_budget, "spdc_budget": a.spdc_budget,
               "state": "Try-1: static=HPOG(scalar+ops+scale+inter,31)+n+load+hist+cfg",
               "variants": {}, "baselines": {}}

    # ---- 训练各变体（多函数 env）× 多个训练 seed + 评估 ----
    if a.skip_train and os.path.exists(a.out):
        results["variants"] = json.load(open(a.out)).get("variants", {})
        print(f"skip-train: 复用 {len(results['variants'])} 个已有 variant 结果")
    else:
        for v in a.variants:
            t0 = time.time()
            per_seed = []
            for ts in a.train_seeds:
                menv = DummyVecEnv([
                    (lambda i=i: MultiFunctionEnv(pool, variant=v, n_levels=a.n_levels,
                                                  seed=ts * 100 + i, noise=a.noise))
                    for i in range(a.n_envs)
                ])
                ppo = PPOPolicy(menv, seed=ts).train(a.timesteps)
                per_seed.append(eval_policy(all_prof, functions, a.patterns, a.seeds, v,
                                            lambda obs, info, env: ppo.act(obs), noise=a.noise))
            m = _agg(per_seed)
            m["per_train_seed"] = [{"reward_per_step": round(p["reward_per_step"], 5),
                                    "success": p["success"], "latency": p["latency"]} for p in per_seed]
            results["variants"][v] = m
            print(f"  [{v:<13}] reward={m['reward_per_step']:+.4f}±{m['reward_per_step_std']:.4f} "
                  f"lat={m['latency']:.1f}ms succ={m['success']} cost={m['cost']:.2e}  ({time.time()-t0:.0f}s)")
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            json.dump(results, open(a.out, "w"), indent=1, ensure_ascii=False)   # 增量落盘防丢

    # ---- 基线（无需训练）----
    # 静态先验：LOO 训练（排除评估函数），零探测
    prior = StaticPrior.fit(exclude=set(functions))
    prior_loo = None
    sp_path = os.path.join(ROOT, "results", "eval", "static_prior.json")
    if os.path.exists(sp_path):
        prior_loo = json.load(open(sp_path))
    results["prior"] = {"type": "StaticPrior(RF, HPOG+n)", "exclude": functions, "loo": prior_loo}
    lab = {r["name"]: r for r in json.load(open(os.path.join(ROOT, "dataset", "labels.json")))}
    diag = {}
    for fn_name in functions:
        n = lab.get(fn_name, {}).get("n") or 1.0
        prof = prior.predict(fn_name, n)
        diag[fn_name] = {"config": list(prof.config()),
                         "pred_multi": round(prof.multi, 3), "true_multi": lab.get(fn_name, {}).get("multi"),
                         "pred_rss": round(prof.rss_mb, 1), "true_rss": lab.get(fn_name, {}).get("rss_mb"),
                         "std": prof.std}
    results["prior"]["diagnostics"] = diag

    def bo_act(budget):
        # BOPolicy 有状态（跨步 GP）；必须按 episode 复用，否则每步重建=固定动作（非 BO）。
        def _act(obs, info, env):
            pol = getattr(env, "_bo_policy", None)
            if pol is None or getattr(pol, "budget", None) != max(1, min(budget, env.space.n_actions)):
                pol = BOPolicy(env, budget=budget, seed=0)
                env._bo_policy = pol
            return pol.act(obs, info)
        return _act

    def cached(factory, attr):
        def _act(obs, info, env):
            pol = getattr(env, attr, None)
            if pol is None:
                pol = factory(env)
                setattr(env, attr, pol)
            return pol.act(obs, info)
        return _act

    baselines = {
        "random": lambda obs, info, env: RandomPolicy(env.space.n_actions, seed=0).act(obs),
        "provider_default": lambda obs, info, env: StaticPolicy(env.space.get_action_id(1, 256, 60)).act(obs),
        "greedy": lambda obs, info, env: GreedyPolicy(env).act(obs, info),
        "greedy_full": lambda obs, info, env: OraclePolicy(env).act(obs, info),
        "bo_online": bo_act(a.bo_budget),
        "prior_only": lambda obs, info, env: PriorPolicy(prior, env).act(obs, info),
        "rule_probe": lambda obs, info, env: RuleProbePolicy(prior, env, budget=a.rule_budget).act(obs, info),
        "history_correct": cached(lambda env: SPDCPolicy(prior, env, budget=0), "_hist_pol"),
        "correct_probe": cached(lambda env: SPDCPolicy(prior, env, budget=a.spdc_budget), "_spdc_pol"),
        "prior_order": cached(lambda env: OrderProbePolicy(prior, env, budget=a.rule_budget, order="prior"), "_po_pol"),
        "random_order": cached(lambda env: OrderProbePolicy(prior, env, budget=a.rule_budget, order="random"), "_ro_pol"),
        "n_order": cached(lambda env: OrderProbePolicy(prior, env, budget=a.rule_budget, order="n_only"), "_no_pol"),
    }
    for name, fn in baselines.items():
        t0 = time.time()
        m = eval_policy(all_prof, functions, a.patterns, a.seeds, "static_n", fn, noise=a.noise)
        results["baselines"][name] = m
        print(f"  [{name:<16}] reward={m['reward_per_step']:+.4f} lat={m['latency']:.1f}ms "
              f"succ={m['success']} probes={m['probes']} cost={m['cost']:.2e}  ({time.time()-t0:.0f}s)")

    # ---- 探测预算 ↔ 性能曲线 ----
    if a.probe_curve:
        def rule_fn(b):
            return lambda obs, info, env: RuleProbePolicy(prior, env, budget=b).act(obs, info)

        def bo_fn(b):
            return bo_act(b)

        budgets = list(a.curve_budgets)
        curve = {"budgets": budgets, "rule_probe": {}, "bo_online": {}}
        for b in budgets:
            m = eval_policy(all_prof, functions, a.patterns, a.seeds, "static_n", rule_fn(b), noise=a.noise)
            curve["rule_probe"][str(b)] = m
            print(f"  [curve rule b={b:<2}] reward={m['reward_per_step']:+.4f} probes={m['probes']} "
                  f"succ={m['success']} lat={m['latency']:.0f}ms cost={m['cost']:.2e}")
        for b in [x for x in budgets if x > 0]:
            m = eval_policy(all_prof, functions, a.patterns, a.seeds, "static_n", bo_fn(b), noise=a.noise)
            curve["bo_online"][str(b)] = m
            print(f"  [curve bo   b={b:<2}] reward={m['reward_per_step']:+.4f} probes={m['probes']} "
                  f"succ={m['success']} lat={m['latency']:.0f}ms cost={m['cost']:.2e}")
        results["probe_curve"] = curve

    # ---- 判据：static_n(joint) > best single；且各单通道 vs load_only ----
    def rp(v):
        return results["variants"].get(v, {}).get("reward_per_step")

    singles = {v: rp(v) for v in BASELINE_VARIANTS if rp(v) is not None}
    best_single = max(singles.values()) if singles else None
    joint = rp("static_n")
    verdict = {
        "best_single": best_single,
        "best_single_variant": max(singles, key=singles.get) if singles else None,
        "joint": joint,
        "delta_joint_minus_best_single": round(joint - best_single, 5)
        if (joint is not None and best_single is not None) else None,
        "joint_beats_single": bool(joint is not None and best_single is not None
                                   and joint > best_single + 1e-9),
        "static_only_vs_load_only": round((rp("static_only") or 0) - (rp("load_only") or 0), 5),
        "n_only_vs_load_only": round((rp("n_only") or 0) - (rp("load_only") or 0), 5),
        "greedy_full_reward": results["baselines"]["greedy_full"]["reward_per_step"],
        "prior_only_reward": results["baselines"]["prior_only"]["reward_per_step"],
        "rule_probe_reward": results["baselines"]["rule_probe"]["reward_per_step"],
        "prior_minus_provider_default": round(
            results["baselines"]["prior_only"]["reward_per_step"]
            - results["baselines"]["provider_default"]["reward_per_step"], 5),
        "prior_minus_greedy": round(
            results["baselines"]["prior_only"]["reward_per_step"]
            - results["baselines"]["greedy"]["reward_per_step"], 5),
        "history_correct_reward": results["baselines"]["history_correct"]["reward_per_step"],
        "correct_probe_reward": results["baselines"]["correct_probe"]["reward_per_step"],
        "correct_minus_history": round(
            results["baselines"]["correct_probe"]["reward_per_step"]
            - results["baselines"]["history_correct"]["reward_per_step"], 5),
        "prior_order_reward": results["baselines"]["prior_order"]["reward_per_step"],
        "random_order_reward": results["baselines"]["random_order"]["reward_per_step"],
        "prior_order_minus_random": round(
            results["baselines"]["prior_order"]["reward_per_step"]
            - results["baselines"]["random_order"]["reward_per_step"], 5),
        "n_order_reward": results["baselines"]["n_order"]["reward_per_step"],
    }
    results["verdict"] = verdict
    print("\n判据:")
    print("  static_only - load_only =", verdict["static_only_vs_load_only"])
    print("  n_only      - load_only =", verdict["n_only_vs_load_only"])
    print("  joint(static_n) - best_single =", verdict["delta_joint_minus_best_single"],
          "-> joint_beats_single =", verdict["joint_beats_single"])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("写盘:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
