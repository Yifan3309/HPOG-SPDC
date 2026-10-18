"""RL 探测预算适配器（M4，ours）。

设计：把"探几次"作为**离散动作** `k ∈ [0, k_max]`，配置选择交给先验候选排序
（与 rule_probe 同序），RL 学习**何时多探/何时不探**。观测在 48 维状态后追加
**先验画像 + 预测方差**（6 维），让策略能按不确定性决定预算。

`k=0` 退化为 prior_only；`k` 固定即 rule_probe 的预算——因此本策略严格包含两者。
"""
from typing import List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .action_space import CONFIG
from .gym_adapter import MaskedEnv
from .profiles import load_profiles
from .service_model import FunctionProfile
from .static_prior import StaticPrior

PRIOR_FEAT_DIM = 6
_EPS = 1e-9


def prior_candidates(prior: StaticPrior, env, n: float):
    """按先验画像给出候选动作排序（先向上探 mem，再向下，再 core/timeout）。"""
    p = prior.predict(env.fn.name, n)
    core, mem, to = p.config()
    ordered = [(core, mem, to)]
    for m in (256, 512, 1024):
        if m != mem:
            ordered.append((core, m, to))
    for m in (128, 256, 512):
        if m != mem:
            ordered.append((core, m, to))
    for c in (1, 2, 4):
        if c != core:
            ordered.append((c, mem, to))
    for t in (120, 300, 900):
        if t != to:
            ordered.append((core, mem, t))
    seen, acts = set(), []
    for cc in ordered:
        if cc in seen:
            continue
        seen.add(cc)
        try:
            acts.append(env.space.get_action_id(*cc))
        except KeyError:
            pass
    return acts, p


def prior_features(p) -> np.ndarray:
    return np.array([
        np.log1p(p.multi), np.log1p(p.rss_mb), np.log1p(max(p.t1_ms, 0.0)),
        p.std.get("log_multi", 0.0), p.std.get("log_rss", 0.0), p.std.get("log_t1", 0.0),
    ], dtype=np.float32)


class ProbeBudgetEnv(gym.Env):
    """单函数：动作 = 探测预算 k；配置 = 先验候选前 k 个中实测最优。"""

    metadata = {"render_modes": []}

    def __init__(self, profile, prior: StaticPrior, variant="static_n", k_max=8,
                 n_levels=3, seed=None, fixed_pattern=None, episode_seed=None, noise="median"):
        self.fp = profile if isinstance(profile, FunctionProfile) else FunctionProfile(profile)
        self.prior = prior
        self.k_max = int(k_max)
        self._inner = MaskedEnv(self.fp, variant=variant, n_levels=n_levels, seed=seed,
                                fixed_pattern=fixed_pattern, episode_seed=episode_seed,
                                noise=noise)
        self.action_space = spaces.Discrete(self.k_max + 1)
        base = len(self._inner.idx)
        self.observation_space = spaces.Box(low=-20.0, high=20.0,
                                            shape=(base + PRIOR_FEAT_DIM,), dtype=np.float32)

    def _aug(self, obs, p) -> np.ndarray:
        return np.concatenate([np.asarray(obs, dtype=np.float32), prior_features(p)])

    def _profile(self):
        n = self._inner._env.peek().get("n") or 1.0
        return self.prior.predict(self.fp.name, n)

    def reset(self, *, seed=None, options=None):
        obs, info = self._inner.reset(seed=seed)
        return self._aug(obs, self._profile()), info

    def step(self, action):
        k = int(action)
        env = self._inner._env
        n = env.peek().get("n") or 1.0
        acts, p = prior_candidates(self.prior, env, n)
        if k > 0 and acts:
            best, best_r = acts[0], -1e18
            for a in acts[:k]:
                r = env.probe(a)
                if r > best_r:
                    best, best_r = a, r
            chosen = best
        else:
            chosen = acts[0]
        obs, r, term, trunc, info = self._inner.step(chosen)
        info["probe_budget"] = k
        return self._aug(obs, p), float(r), term, trunc, info


class ProbeBudgetMultiEnv(gym.Env):
    """训练用：每 episode 随机抽函数；动作 = 探测预算。"""

    metadata = {"render_modes": []}

    def __init__(self, profiles=None, prior: Optional[StaticPrior] = None,
                 variant="static_n", k_max=8, n_levels=3, seed=None, noise="median"):
        self.profiles = [FunctionProfile(p) if isinstance(p, dict) else p
                         for p in (profiles or load_profiles())]
        self.prior = prior
        self.variant = variant
        self.k_max = int(k_max)
        self.n_levels = n_levels
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(self.k_max + 1)
        base = len(MaskedEnv(self.profiles[0], variant=variant).idx)
        self.observation_space = spaces.Box(low=-20.0, high=20.0,
                                            shape=(base + PRIOR_FEAT_DIM,), dtype=np.float32)
        self._inner: Optional[ProbeBudgetEnv] = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        fp = self.profiles[int(self.rng.integers(len(self.profiles)))]
        ep_seed = int(self.rng.integers(1 << 30))
        self._inner = ProbeBudgetEnv(fp, self.prior, variant=self.variant, k_max=self.k_max,
                                     n_levels=self.n_levels, seed=ep_seed, noise=self.noise)
        obs, info = self._inner.reset()
        info["function"] = fp.name
        return obs, info

    def step(self, action):
        return self._inner.step(action)
