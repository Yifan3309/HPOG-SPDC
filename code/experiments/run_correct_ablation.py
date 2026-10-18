"""SPDC 消融：regime × 策略 × 猜测预算。

预注册 regime：
  R0 默认（64 步, noise=median, cfg_scale=1）
  R1 短 episode（16 步，冷启动占比高）
  R2 强漂移（noise=worst）
  R3 配置特异（cfg_noise_scale=2）

核心消融：同预算 prior_order / random_order / n_order；SPDC vs history_correct vs prior_only。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from faasenv.gym_adapter import MaskedEnv  # noqa: E402
from faasenv.profiles import REPRESENTATIVE_POOL, load_profiles  # noqa: E402
from faasenv.service_model import FunctionProfile  # noqa: E402
from faasenv.static_prior import StaticPrior  # noqa: E402
from policies import GreedyPolicy, RandomPolicy, StaticPolicy  # noqa: E402
from policies.bo_policy import BOPolicy  # noqa: E402
from policies.correct_probe import OrderProbePolicy, SPDCPolicy  # noqa: E402
from policies.prior_policy import PriorPolicy  # noqa: E402

REGIMES = {
    "R0": dict(n_steps=64, noise="median", cfg_noise_scale=1.0),
    "R1": dict(n_steps=16, noise="median", cfg_noise_scale=1.0),
    "R2": dict(n_steps=64, noise="worst", cfg_noise_scale=1.0),
    "R3": dict(n_steps=64, noise="median", cfg_noise_scale=2.0),
    "R4": dict(n_steps=64, noise="median", cfg_noise_scale=1.0,
               mem_cap_at_step=32, mem_cap_mb=512, max_consec_fail=3),
}


def _metrics(trace, term):
    if not trace:
        return dict(reward_per_step=0.0, latency=0.0, success=0.0, cost=0.0, probes=0.0)
    n = len(trace)
    return dict(
        reward_per_step=round(float(np.sum([x["reward"] for x in trace])) / n, 5),
        latency=round(float(np.mean([x["mean_latency_ms"] for x in trace])), 3),
        success=round(float(np.mean([x["success_rate"] for x in trace])), 4),
        cost=round(float(np.sum([x["cost_usd"] for x in trace])), 6),
        probes=round(float(np.sum([x.get("n_probes_step", 0) for x in trace])), 2),
    )


def _cached(factory, attr):
    def act(obs, info, env):
        pol = getattr(env, attr, None)
        if pol is None:
            pol = factory(env)
            setattr(env, attr, pol)
        return pol.act(obs, info)
    return act


def build_policies(prior, budget):
    return {
        "random": lambda obs, info, env: RandomPolicy(env.space.n_actions, seed=0).act(obs),
        "provider_default": lambda obs, info, env: StaticPolicy(env.space.get_action_id(1, 256, 60)).act(obs),
        "greedy": lambda obs, info, env: GreedyPolicy(env).act(obs, info),
        "prior_only": lambda obs, info, env: PriorPolicy(prior, env).act(obs, info),
        "history_correct": _cached(lambda env: SPDCPolicy(prior, env, budget=0), "_hc"),
        "correct_probe": _cached(lambda env: SPDCPolicy(prior, env, budget=budget), "_cp"),
        "prior_order": _cached(lambda env: OrderProbePolicy(prior, env, budget=budget, order="prior"), "_po"),
        "random_order": _cached(lambda env: OrderProbePolicy(prior, env, budget=budget, order="random"), "_ro"),
        "n_order": _cached(lambda env: OrderProbePolicy(prior, env, budget=budget, order="n_only"), "_no"),
    }


def eval_regime(profiles, functions, patterns, seeds, prior, budget, cfg):
    out = {}
    for pname, fn in build_policies(prior, budget).items():
        eps = []
        for name in functions:
            fp = profiles[name]
            for pat in patterns:
                for sd in seeds:
                    menv = MaskedEnv(fp, variant="static_n", seed=0, fixed_pattern=pat,
                                     episode_seed=sd, noise=cfg["noise"], n_steps=cfg["n_steps"],
                                     cfg_noise_scale=cfg["cfg_noise_scale"],
                                     mem_cap_at_step=cfg.get("mem_cap_at_step"),
                                     mem_cap_mb=cfg.get("mem_cap_mb"),
                                     max_consec_fail=cfg.get("max_consec_fail", 1))
                    obs, _ = menv.reset()
                    inner = menv._env
                    trace, done, term = [], False, False
                    while not done:
                        a = fn(obs, inner.peek(), inner)
                        obs, r, term, trunc, si = menv.step(a)
                        trace.append(si)
                        done = term or trunc
                    eps.append(_metrics(trace, term))
        agg = {k: round(float(np.mean([e[k] for e in eps])), 5) for k in eps[0]}
        out[pname] = agg
        print(f"    {pname:16} R={agg['reward_per_step']:+.4f} succ={agg['success']} "
              f"probes={agg['probes']:.0f} lat={agg['latency']:.0f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", nargs="*", default=list(REGIMES))
    ap.add_argument("--functions", nargs="*", default=list(REPRESENTATIVE_POOL))
    ap.add_argument("--patterns", nargs="*", default=["sine", "spike", "decay", "random"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "eval", "correct_ablation.json"))
    a = ap.parse_args()

    all_prof = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    functions = [n for n in a.functions if n in all_prof]
    prior = StaticPrior.fit(exclude=set(functions))

    result = {"functions": functions, "patterns": a.patterns, "seeds": a.seeds,
              "budget": a.budget, "regimes": {}}
    for rid in a.regimes:
        cfg = REGIMES[rid]
        print(f"\n=== {rid}: {cfg} ===")
        result["regimes"][rid] = {"cfg": cfg,
                                  "policies": eval_regime(all_prof, functions, a.patterns,
                                                          a.seeds, prior, a.budget, cfg)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("\n写盘:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
