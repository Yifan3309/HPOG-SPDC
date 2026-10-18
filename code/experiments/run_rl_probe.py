"""M4：RL 探测预算策略（ours）训练 + 评估。

动作 = 每步探测次数 k ∈ [0, K]；配置由静态先验候选排序 + 实测取优（`ProbeBudgetEnv`）。
观测 = 48 维状态 + 先验画像/方差 6 维 → PPO 学"何时多探"。
对比：`results/eval/gate_try1.json` 的 prior_only/rule_probe/bo_online/PPO。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from faasenv.probe_adapter import ProbeBudgetEnv, ProbeBudgetMultiEnv  # noqa: E402
from faasenv.profiles import REPRESENTATIVE_POOL, load_profiles  # noqa: E402
from faasenv.static_prior import StaticPrior  # noqa: E402
from faasenv.service_model import FunctionProfile  # noqa: E402
from policies.ppo_policy import PPOPolicy  # noqa: E402


def _metrics(trace, term):
    if not trace:
        return dict(reward_per_step=0.0, latency=0.0, success=0.0, cold=0.0,
                    cost=0.0, probes=0.0, steps=0, terminated=term)
    n = len(trace)
    return dict(
        reward_per_step=round(float(np.sum([x["reward"] for x in trace])) / n, 5),
        latency=round(float(np.mean([x["mean_latency_ms"] for x in trace])), 3),
        success=round(float(np.mean([x["success_rate"] for x in trace])), 4),
        cold=round(float(np.mean([x["cold_rate"] for x in trace])), 4),
        cost=round(float(np.sum([x["cost_usd"] for x in trace])), 6),
        probes=round(float(np.sum([x.get("n_probes_step", 0) for x in trace])), 2),
        steps=n, terminated=bool(term),
    )


def eval_probe(profiles, functions, patterns, seeds, prior, ppo, k_max, noise):
    eps = []
    for name in functions:
        fp = profiles[name]
        for pat in patterns:
            for sd in seeds:
                env = ProbeBudgetEnv(fp, prior, variant="static_n", k_max=k_max, seed=0,
                                     fixed_pattern=pat, episode_seed=sd, noise=noise)
                obs, _ = env.reset()
                trace, done, term = [], False, False
                while not done:
                    a = ppo.act(obs)
                    obs, r, term, trunc, info = env.step(a)
                    trace.append(info)
                    done = term or trunc
                eps.append(_metrics(trace, term))
    keys = ["reward_per_step", "latency", "success", "cold", "cost", "probes"]
    out = {k: round(float(np.mean([e[k] for e in eps])), 5) for k in keys}
    out["terminated_rate"] = round(float(np.mean([1.0 if e["terminated"] else 0.0 for e in eps])), 4)
    out["n_episodes"] = len(eps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", nargs="*", default=list(REPRESENTATIVE_POOL))
    ap.add_argument("--patterns", nargs="*", default=["sine", "spike", "decay", "random"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2], help="评估 episode seed")
    ap.add_argument("--train-seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--timesteps", type=int, default=int(os.environ.get("TIMESTEPS", "100000")))
    ap.add_argument("--n-envs", type=int, default=int(os.environ.get("N_ENVS", "8")))
    ap.add_argument("--k-max", type=int, default=int(os.environ.get("K_MAX", "8")))
    ap.add_argument("--noise", default=os.environ.get("NOISE", "median"),
                    choices=["none", "median", "worst"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "eval", "rl_probe.json"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.functions = a.functions[:1]
        a.patterns = ["sine"]
        a.seeds = [0]
        a.train_seeds = [0]
        a.timesteps = 5000

    all_prof = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    functions = [n for n in a.functions if n in all_prof]
    pool = list(all_prof.values())
    prior = StaticPrior.fit(exclude=set(functions))
    print(f"rl_probe: functions={functions} k_max={a.k_max} noise={a.noise} "
          f"timesteps={a.timesteps} train_seeds={a.train_seeds}")

    per_seed = []
    for ts in a.train_seeds:
        t0 = time.time()
        venv = DummyVecEnv([
            (lambda i=i: ProbeBudgetMultiEnv(pool, prior, k_max=a.k_max,
                                             seed=ts * 100 + i, noise=a.noise))
            for i in range(a.n_envs)
        ])
        ppo = PPOPolicy(venv, seed=ts).train(a.timesteps)
        m = eval_probe(all_prof, functions, a.patterns, a.seeds, prior, ppo, a.k_max, a.noise)
        per_seed.append(m)
        print(f"  [train seed {ts}] R={m['reward_per_step']:+.4f} succ={m['success']} "
              f"probes={m['probes']:.0f} lat={m['latency']:.0f} cost={m['cost']:.2f} ({time.time()-t0:.0f}s)")

    keys = ["reward_per_step", "latency", "success", "cold", "cost", "probes"]
    agg = {}
    for k in keys:
        xs = [m[k] for m in per_seed]
        agg[k] = round(float(np.mean(xs)), 5)
        agg[k + "_std"] = round(float(np.std(xs)), 5)

    res = {"functions": functions, "patterns": a.patterns, "seeds": a.seeds,
           "train_seeds": a.train_seeds, "timesteps": a.timesteps,
           "k_max": a.k_max, "noise": a.noise, "variant": "static_n+prior6",
           "agg": agg, "per_train_seed": per_seed}
    gate = os.path.join(ROOT, "results", "eval", "gate_try1.json")
    if os.path.exists(gate):
        g = json.load(open(gate))
        res["context"] = {"baselines": {k: v["reward_per_step"] for k, v in g.get("baselines", {}).items()},
                          "variants": {k: v["reward_per_step"] for k, v in g.get("variants", {}).items()}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\nRL_PROBE agg: R={agg['reward_per_step']:+.4f}±{agg['reward_per_step_std']:.4f} "
          f"succ={agg['success']} probes={agg['probes']:.0f} lat={agg['latency']:.0f}")
    print("写盘:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
