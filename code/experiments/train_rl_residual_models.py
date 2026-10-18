"""训练用于真机迁移的残差 PPO 模型（拓展，非 pilot 覆盖）。

与 pilot 的区别（为了 sim→real 公平）：
  * prior 用 per-function 口径：每个评测函数 `StaticPrior.fit(exclude={fn})`，
    与真机 `ow_policy_eval.run_real` 完全一致；
  * `rho_rss` 不做成功衰减（与真机 `RealSPDC._absorb` 一致）；
  * 只保存模型，不覆盖 `results/ext/rl_residual_pilot.json`。

用法：
  ./.venv-gate/bin/python code/experiments/train_rl_residual_models.py \
      --seeds 0 --timesteps 50000 --save-dir results/ext/models --parity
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

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from faasenv.gym_adapter import MaskedEnv  # noqa: E402
from faasenv.profiles import REPRESENTATIVE_POOL, load_profiles  # noqa: E402
from faasenv.residual_adapter import (  # noqa: E402
    BiasedPrior, ResidualProbeEnv, ResidualProbeMultiEnv)
from faasenv.service_model import FunctionProfile  # noqa: E402
from faasenv.static_prior import StaticPrior  # noqa: E402
from policies.correct_probe import SPDCPolicy  # noqa: E402
from policies.ppo_policy import PPOPolicy  # noqa: E402


def build_prior_book(functions):
    return {fn: StaticPrior.fit(exclude={fn}) for fn in functions}


def train_one(seed, timesteps, n_envs, prior_book, pool, outdir,
              noise="median", rss_decay=False):
    venv = DummyVecEnv([
        (lambda i=i: ResidualProbeMultiEnv(
            pool, priors=prior_book, seed=seed * 100 + i, noise=noise,
            sigma_t1=0.4, sigma_multi=0.2, sigma_rss=0.4,
            strong_prob=0.2, r4_frac=0.25, rss_decay=rss_decay))
        for i in range(n_envs)
    ])
    ppo = PPOPolicy(venv, seed=seed, n_steps=128, batch_size=256,
                    net_arch=(64, 64)).train(timesteps)
    path = os.path.join(outdir, f"ppo_residual_s{seed}.zip")
    ppo.model.save(path)
    return path


def _episode(env, policy):
    obs, _ = env.reset()
    trace, done = [], False
    while not done:
        a = policy.act(obs)
        obs, _, term, trunc, info = env.step(a)
        trace.append(info)
        done = term or trunc
    if not trace:
        return 0.0
    return float(np.mean([x["reward"] for x in trace]))


def parity(model_path, functions, prior_book, outdir, pattern="sine", seed=0):
    model = PPO.load(model_path, device="cpu")
    out = {}
    for fn in functions:
        fp = FunctionProfile(next(p for p in load_profiles() if p["name"] == fn))
        row = {}
        for sname, bias in (("std", (1.0, 1.0, 1.0)),
                            ("bias", (0.5, 1.0, 0.5))):
            bp = BiasedPrior(prior_book[fn], *bias)
            env = ResidualProbeEnv(fp, bp, variant="static_n", fixed_pattern=pattern,
                                   episode_seed=seed, noise="median",
                                   rss_decay=False)
            obs, _ = env.reset()
            done, rewards = False, []
            while not done:
                a, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(int(a))
                rewards.append(info["reward"])
                done = term or trunc
            res_r = float(np.mean(rewards)) if rewards else 0.0

            menv = MaskedEnv(fp, variant="static_n", fixed_pattern=pattern,
                             episode_seed=seed, noise="median")
            obs, _ = menv.reset()
            hist = SPDCPolicy(bp, menv._env, budget=0)
            done, hrs = False, []
            while not done:
                a = hist.act(obs, menv._env.peek())
                obs, _, term, trunc, info = menv.step(a)
                hrs.append(info["reward"])
                done = term or trunc
            hist_r = float(np.mean(hrs)) if hrs else 0.0
            row[sname] = {"residual": round(res_r, 4), "history": round(hist_r, 4),
                          "delta": round(res_r - hist_r, 4)}
        out[fn] = row
        print(f"  parity {fn:24} " + "  ".join(
            f"{s}: res={row[s]['residual']:+.3f} hist={row[s]['history']:+.3f} "
            f"d={row[s]['delta']:+.3f}" for s in ("std", "bias")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--timesteps", type=int, default=50000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--save-dir", default=os.path.join(ROOT, "results", "ext", "models"))
    ap.add_argument("--noise", default="median", choices=["none", "median", "worst"])
    ap.add_argument("--rss-decay", action="store_true",
                    help="与 pilot 一致；默认关闭以匹配真机 RealSPDC")
    ap.add_argument("--parity", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.save_dir, exist_ok=True)
    functions = list(REPRESENTATIVE_POOL)
    prior_book = build_prior_book(functions)
    pool = [FunctionProfile(p) for p in load_profiles()]
    print(f"train transfer residual: seeds={a.seeds} steps={a.timesteps} "
          f"envs={a.n_envs} prior=per-function rss_decay={a.rss_decay}")

    meta = {"functions": functions, "prior": "per-function exclude={fn}",
            "rss_decay": bool(a.rss_decay), "timesteps": a.timesteps,
            "n_envs": a.n_envs, "noise": a.noise,
            "sigma": [0.4, 0.2, 0.4], "strong_prob": 0.2, "r4_frac": 0.25,
            "models": {}}
    for seed in a.seeds:
        t0 = time.time()
        path = train_one(seed, a.timesteps, a.n_envs, prior_book, pool,
                         a.save_dir, noise=a.noise, rss_decay=a.rss_decay)
        meta["models"][str(seed)] = {"path": path,
                                     "train_seconds": round(time.time() - t0, 1)}
        print(f"  seed {seed} -> {path} ({time.time()-t0:.0f}s)")
        json.dump(meta, open(os.path.join(a.save_dir, "metadata.json"), "w"),
                  indent=1, ensure_ascii=False)

    if a.parity:
        print("===== sim parity (sine, seed 0) =====")
        parity_out = parity(meta["models"][str(a.seeds[0])]["path"],
                            functions, prior_book, a.save_dir)
        meta["parity_sine_seed0"] = parity_out
        json.dump(meta, open(os.path.join(a.save_dir, "metadata.json"), "w"),
                  indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
