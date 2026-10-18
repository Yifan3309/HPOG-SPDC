"""拓展 Pilot：残差 PPO（纯仿真）。

基座 SPDC；PPO 学 3 个残差动作 {accept, probe_up, probe_down}。
训练时对 prior 注入偏差（模拟真机标定错误）；评估 std / held-out bias / R4。
输出 results/ext/rl_residual_pilot.json；不触碰主体结果。
"""
import argparse
import json
import math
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

from faasenv.gym_adapter import MaskedEnv  # noqa: E402
from faasenv.profiles import REPRESENTATIVE_POOL, load_profiles  # noqa: E402
from faasenv.residual_adapter import (  # noqa: E402
    BiasedPrior, ResidualProbeEnv, ResidualProbeMultiEnv)
from faasenv.service_model import FunctionProfile  # noqa: E402
from faasenv.static_prior import StaticPrior  # noqa: E402
from policies.correct_probe import OrderProbePolicy, SPDCPolicy  # noqa: E402
from policies.ppo_policy import PPOPolicy  # noqa: E402

SETTINGS = {
    "std": {"bias": (1.0, 1.0, 1.0), "r4": False},
    # held-out: 模拟真机“先验低估”——encrypt 低估 t1、resnet 低估 rss
    "bias": {"bias": (0.5, 1.0, 0.5), "r4": False},
    "r4": {"bias": (1.0, 1.0, 1.0), "r4": True},
}
BASELINES = ("history_correct", "correct_probe", "rule_probe")
POLICIES = ("residual",) + BASELINES


def _metrics(trace, term):
    if not trace:
        return dict(reward=0.0, latency=0.0, success=0.0, probes=0.0,
                    cost=0.0, steps=0, terminated=bool(term))
    n = len(trace)
    return dict(
        reward=float(np.mean([x["reward"] for x in trace])),
        latency=float(np.mean([x["mean_latency_ms"] for x in trace])),
        success=float(np.mean([x["success_rate"] for x in trace])),
        probes=float(np.sum([x.get("n_probes_step", 0) for x in trace])),
        cost=float(np.sum([x["cost_usd"] for x in trace])),
        steps=n, terminated=bool(term),
    )


def _r4_kw(r4):
    if not r4:
        return {}
    return {"mem_cap_at_step": 32, "mem_cap_mb": 512, "max_consec_fail": 3}


def _run_baseline(pname, bp, fp, pat, sd, noise, r4):
    menv = MaskedEnv(fp, variant="static_n", seed=0, fixed_pattern=pat,
                     episode_seed=sd, noise=noise, **_r4_kw(r4))
    obs, _ = menv.reset()
    inner = menv._env
    if pname == "history_correct":
        pol = SPDCPolicy(bp, inner, budget=0)
    elif pname == "correct_probe":
        pol = SPDCPolicy(bp, inner, budget=2)
    elif pname == "rule_probe":
        pol = OrderProbePolicy(bp, inner, budget=4, order="prior")
    else:
        raise KeyError(pname)
    trace, done, term = [], False, False
    while not done:
        a = pol.act(obs, inner.peek())
        obs, _, term, trunc, info = menv.step(a)
        trace.append(info)
        done = term or trunc
    return _metrics(trace, term)


def _run_residual(ppo, bp, fp, pat, sd, noise, r4):
    env = ResidualProbeEnv(fp, bp, variant="static_n", seed=0, fixed_pattern=pat,
                           episode_seed=sd, noise=noise, r4=r4)
    obs, info = env.reset()
    trace, done, term = [], False, False
    while not done:
        a = ppo.act(obs)
        obs, _, term, trunc, info = env.step(a)
        trace.append(info)
        done = term or trunc
    return _metrics(trace, term)


def eval_setting(prior, profiles, functions, patterns, seeds, ppo, noise, cfg):
    out = {p: [] for p in POLICIES}
    for name in functions:
        fp = profiles[name]
        for pat in patterns:
            for sd in seeds:
                bp = BiasedPrior(prior, *cfg["bias"])
                for pname in BASELINES:
                    out[pname].append(_run_baseline(pname, bp, fp, pat, sd, noise, cfg["r4"]))
                out["residual"].append(_run_residual(ppo, bp, fp, pat, sd, noise, cfg["r4"]))
    return out


def _boot_ci(xs, n=2000, seed=0):
    if not xs:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.asarray(xs, dtype=np.float64)
    means = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n)]
    means.sort()
    return float(means[int(0.025 * n)]), float(means[int(0.975 * n)])


def _agg(eps):
    keys = ("reward", "latency", "success", "probes", "cost")
    return {k: round(float(np.mean([e[k] for e in eps])), 5) for k in keys} | {
        "n": len(eps),
        "terminated_rate": round(float(np.mean([1.0 if e["terminated"] else 0.0
                                                for e in eps])), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", nargs="*", default=list(REPRESENTATIVE_POOL))
    ap.add_argument("--patterns", nargs="*", default=["sine", "spike", "decay", "random"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--train-seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--timesteps", type=int, default=50000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--noise", default="median", choices=["none", "median", "worst"])
    ap.add_argument("--sigma-t1", type=float, default=0.4)
    ap.add_argument("--sigma-multi", type=float, default=0.2)
    ap.add_argument("--sigma-rss", type=float, default=0.4)
    ap.add_argument("--strong-prob", type=float, default=0.2)
    ap.add_argument("--r4-frac", type=float, default=0.25)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ext", "rl_residual_pilot.json"))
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
    print(f"residual pilot: functions={functions} patterns={a.patterns} "
          f"seeds={a.seeds} train_seeds={a.train_seeds} steps={a.timesteps} "
          f"noise={a.noise} bias_sigma=({a.sigma_t1},{a.sigma_multi},{a.sigma_rss})")

    per_seed = []
    for ts in a.train_seeds:
        t0 = time.time()
        venv = DummyVecEnv([
            (lambda i=i: ResidualProbeMultiEnv(
                pool, prior, seed=ts * 100 + i, noise=a.noise,
                sigma_t1=a.sigma_t1, sigma_multi=a.sigma_multi,
                sigma_rss=a.sigma_rss, strong_prob=a.strong_prob,
                r4_frac=a.r4_frac))
            for i in range(a.n_envs)
        ])
        ppo = PPOPolicy(venv, seed=ts, n_steps=128, batch_size=256,
                        net_arch=(64, 64)).train(a.timesteps)
        res = {"train_seed": ts, "settings": {}}
        for sname, cfg in SETTINGS.items():
            eps = eval_setting(prior, all_prof, functions, a.patterns, a.seeds,
                               ppo, a.noise, cfg)
            res["settings"][sname] = {p: _agg(v) for p, v in eps.items()}
            res["settings"][sname]["_raw_residual_minus_history"] = [
                round(float(r["reward"] - h["reward"]), 6)
                for r, h in zip(eps["residual"], eps["history_correct"])]
        per_seed.append(res)
        print(f"  [train seed {ts}] " + " | ".join(
            f"{s}: res={res['settings'][s]['residual']['reward']:+.3f} "
            f"hist={res['settings'][s]['history_correct']['reward']:+.3f}"
            for s in SETTINGS) + f"  ({time.time()-t0:.0f}s)")
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({"config": vars(a) | {"settings": SETTINGS},
                   "per_train_seed": per_seed}, open(a.out, "w"),
                  indent=1, ensure_ascii=False)

    # 聚合 + 配对 CI
    agg = {}
    for sname in SETTINGS:
        agg[sname] = {}
        for pname in POLICIES:
            vals = [r["settings"][sname][pname]["reward"] for r in per_seed]
            agg[sname][pname] = {
                "reward_mean": round(float(np.mean(vals)), 5),
                "reward_std": round(float(np.std(vals)), 5),
                **{k: round(float(np.mean([r["settings"][sname][pname][k]
                                           for r in per_seed])), 4)
                   for k in ("success", "latency", "probes", "cost", "terminated_rate")},
            }
        diffs = []
        for r in per_seed:
            diffs += r["settings"][sname]["_raw_residual_minus_history"]
        lo, hi = _boot_ci(diffs)
        agg[sname]["residual_minus_history"] = {
            "mean": round(float(np.mean(diffs)), 5),
            "ci95": [round(lo, 5), round(hi, 5)],
            "n": len(diffs),
        }
        for pname in ("correct_probe", "rule_probe"):
            d = [r["settings"][sname]["residual"]["reward"]
                 - r["settings"][sname][pname]["reward"] for r in per_seed]
            agg[sname][f"residual_minus_{pname}"] = {"mean": round(float(np.mean(d)), 5)}

    std_ok = agg["std"]["residual"]["reward_mean"] >= agg["std"]["history_correct"]["reward_mean"] - 0.005
    bias_ok = (agg["bias"]["residual"]["reward_mean"] >= agg["bias"]["history_correct"]["reward_mean"] + 0.010
               and agg["bias"]["residual"]["reward_mean"] >= agg["bias"]["correct_probe"]["reward_mean"] - 0.005)
    r4_ok = agg["r4"]["residual"]["reward_mean"] >= agg["r4"]["history_correct"]["reward_mean"]
    verdict = {"std_ok": bool(std_ok), "bias_ok": bool(bias_ok), "r4_ok": bool(r4_ok),
               "pass": bool(std_ok and bias_ok and r4_ok)}

    payload = {"config": vars(a) | {"settings": SETTINGS},
               "per_train_seed": per_seed, "agg": agg, "verdict": verdict}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(payload, open(a.out, "w"), indent=1, ensure_ascii=False)

    print("\n===== agg =====")
    for sname in SETTINGS:
        print(f"[{sname}]")
        for pname in POLICIES:
            m = agg[sname][pname]
            print(f"  {pname:18} R={m['reward_mean']:+.3f}±{m['reward_std']:.3f} "
                  f"succ={m['success']:.3f} probes={m['probes']:.2f} "
                  f"lat={m['latency']:.0f}ms")
        d = agg[sname]["residual_minus_history"]
        print(f"  paired residual-history: {d['mean']:+.3f} CI={d['ci95']}")
    print("\nverdict:", verdict)
    print("写盘:", a.out)
    return 0 if verdict["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
