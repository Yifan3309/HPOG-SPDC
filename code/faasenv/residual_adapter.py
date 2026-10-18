"""残差 PPO 适配器（拓展，Pilot）。

基座：SPDC 的先验候选排序给出 a0=(core, mem, to)。
动作（3）：
  0 accept      执行 a0
  1 probe_up    探候选列表中更高 mem 的下一档；实测优于预测 a0 才切换
  2 probe_down  探更低 mem 的下一档
  3 probe_prior 探 prior 排序中的下一候选（可跨 core/timeout）
观测：48 维 state + 先验 6 维 + 残差 10 维。
训练时对 prior 注入偏差（BiasedPrior），模拟真机的系统性标定错误。
"""
import math
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import REWARD_WEIGHTS, SWITCH_PENALTY
from .gym_adapter import MaskedEnv
from .probe_adapter import PRIOR_FEAT_DIM, prior_candidates, prior_features
from .profiles import load_profiles
from .service_model import FunctionProfile
from .static_prior import Profile, StaticPrior

RESID_FEAT_DIM = 10
_RHO_CLAMP = 1.5


class BiasedPrior:
    """包装 StaticPrior：对预测画像乘偏差（不碰仿真真值）。"""

    def __init__(self, prior: StaticPrior, b_t1: float = 1.0,
                 b_multi: float = 1.0, b_rss: float = 1.0):
        self.prior = prior
        self.b_t1 = float(b_t1)
        self.b_multi = float(b_multi)
        self.b_rss = float(b_rss)
        self._cache = {}

    def predict(self, name: str, n: float) -> Profile:
        key = (name, round(float(n), 3), self.b_t1, self.b_multi, self.b_rss)
        if key in self._cache:
            return self._cache[key]
        p = self.prior.predict(name, n)
        q = Profile(t1_ms=p.t1_ms * self.b_t1,
                    multi=max(1.0, p.multi * self.b_multi),
                    rss_mb=p.rss_mb * self.b_rss,
                    std=dict(p.std))
        self._cache[key] = q
        return q


class ResidualProbeEnv(gym.Env):
    """单函数：3 个残差动作；基座配置来自 prior_candidates。"""

    metadata = {"render_modes": []}

    def __init__(self, profile, prior, variant="static_n", n_levels=3, seed=None,
                 fixed_pattern=None, episode_seed=None, noise="median",
                 n_steps=None, cfg_noise_scale=1.0, r4=False, rss_decay=True):
        self.fp = profile if isinstance(profile, FunctionProfile) else FunctionProfile(profile)
        self.prior = prior
        self.n_steps = n_steps
        self._r4 = bool(r4)
        self._rss_decay = 0.98 if rss_decay else 1.0
        self._inner = MaskedEnv(
            self.fp, variant=variant, n_levels=n_levels, seed=seed,
            fixed_pattern=fixed_pattern, episode_seed=episode_seed, noise=noise,
            n_steps=n_steps, cfg_noise_scale=cfg_noise_scale,
            mem_cap_at_step=32 if r4 else None,
            mem_cap_mb=512 if r4 else None,
            max_consec_fail=3 if r4 else 1,
        )
        self.action_space = spaces.Discrete(4)
        base = len(self._inner.idx)
        self.observation_space = spaces.Box(low=-20.0, high=20.0,
                                            shape=(base + PRIOR_FEAT_DIM + RESID_FEAT_DIM,),
                                            dtype=np.float32)
        self._last_info = None
        self.last = None                 # (action, n, lam, base_lat)
        self.rho_env = 0.0
        self.rho_rss = 0.0
        self.rho_cfg = {}
        self.n_obs = {}
        self.n_env = 0
        self.last_succ = 1.0
        self.last_lat = None
        self.last_base = None
        self.window_idx = 0

    # ---------- 预测 ----------
    def _base_lat(self, a, n, lam, p) -> float:
        cfg = self._inner._env.space.get_configuration(a)
        spd = 1.0 + max(0.0, p.multi - 1.0) * (cfg.core - 1) / 3.0
        svc = p.t1_ms / max(spd, 1e-3)
        ce = self._inner.sm.effective_cores(cfg.core, cfg.mem_mb)
        rho = lam * (svc / 1000.0) / max(ce, 0.25)
        wait = svc * rho / max(1.0 - min(rho, 0.95), 0.05) if rho < 1 else 1e5
        return svc + wait

    def _pred_score(self, a, n, lam, p) -> float:
        cfg = self._inner._env.space.get_configuration(a)
        lat = self._base_lat(a, n, lam, p) * math.exp(
            self.rho_env + self.rho_cfg.get(a, 0.0))
        rss = p.rss_mb * math.exp(self.rho_rss) * math.exp(
            2.0 * p.std.get("log_rss", 0.5))
        if rss > cfg.mem_mb and rss > 0:
            return -1e3 - (rss - cfg.mem_mb) / max(cfg.mem_mb, 1)
        to_ms = cfg.timeout_s * 1000.0
        lat_ucb = lat * math.exp(1.5 * p.std.get("log_t1", 0.5))
        ok = lat_ucb <= to_ms
        billed = min(lat, to_ms)
        cost = self._inner.sm.cost_usd(cfg, billed)
        s = (REWARD_WEIGHTS["latency"] * (1.0 - min(billed / 3000.0, 1.0))
             + REWARD_WEIGHTS["cost"] * (1.0 - min(cost / 1e-4, 1.0))
             + REWARD_WEIGHTS["sla"] * (1.0 if (lat < 500.0 and ok) else 0.0)
             + REWARD_WEIGHTS["availability"] * (1.0 if ok else 0.0))
        if self.last is not None:
            prev = self._inner._env.space.get_configuration(self.last[0])
            if cfg.as_tuple() != prev.as_tuple():
                s -= SWITCH_PENALTY
        return s

    # ---------- 修正 ----------
    def _absorb(self, obs_lat, succ):
        if self.last is None or self._last_info is None:
            return
        if obs_lat is None or obs_lat <= 0:
            return
        a, n, lam, base = self.last
        if base <= 1e-6:
            return
        resid = math.log(max(float(obs_lat), 1e-3) / max(base, 1e-3))
        self.n_env += 1
        self.rho_env = float(np.clip(
            self.rho_env + (resid - self.rho_env) / self.n_env, -_RHO_CLAMP, _RHO_CLAMP))
        self.rho_cfg[a] = float(np.clip(
            0.7 * self.rho_cfg.get(a, 0.0) + 0.3 * (resid - self.rho_env),
            -_RHO_CLAMP, _RHO_CLAMP))
        self.n_obs[a] = self.n_obs.get(a, 0) + 1
        succ = 1.0 if succ is None else float(succ)
        if succ < 0.5:
            self.rho_rss = float(np.clip(self.rho_rss + 0.3, 0.0, _RHO_CLAMP))
        elif succ > 0.95:
            self.rho_rss = float(np.clip(self.rho_rss * self._rss_decay, 0.0, _RHO_CLAMP))
        self.last_succ = succ
        self.last_lat = float(obs_lat)
        self.last_base = float(base)

    # ---------- 观测 ----------
    def _obs(self, obs, p, n, lam, a) -> np.ndarray:
        cfg = self._inner._env.space.get_configuration(a)
        pred_lat = self._base_lat(a, n, lam, p)
        lat_ref = max(3000.0, 2.5 * p.t1_ms)
        last_ratio = 0.0
        if self.last_lat is not None and self.last_base and self.last_base > 1e-6:
            last_ratio = math.log(max(self.last_lat, 1e-3) / self.last_base)
        resid = np.array([
            math.log(max(cfg.mem_mb, 1) / 1024.0),
            math.log(max(cfg.timeout_s, 1) / 900.0),
            np.clip(math.log(max(pred_lat, 1.0) / lat_ref), -5.0, 5.0),
            np.clip(math.log(max(p.rss_mb, 1.0) / max(cfg.mem_mb, 1)), -5.0, 5.0),
            self.rho_env,
            self.rho_cfg.get(a, 0.0),
            float(self.last_succ),
            np.clip(last_ratio, -5.0, 5.0),
            min(self.n_obs.get(a, 0), 10) / 10.0,
            self.window_idx / max(self.n_steps or 64, 1),
        ], dtype=np.float32)
        return np.concatenate([np.asarray(obs, dtype=np.float32),
                               prior_features(p), resid]).astype(np.float32)

    def _base_action(self, n, lam, p) -> int:
        """SPDC-History 的动作：修正后 score 最大的配置（与 budget=0 对齐）。"""
        env = self._inner._env
        acts = list(range(env.space.n_actions))
        if self._r4:
            acts = [a for a in acts if env.space.get_configuration(a).mem_mb <= 512]
        return int(max(acts, key=lambda a: self._pred_score(a, n, lam, p)))

    def _neighbors(self, a0):
        """固定 core/timeout，只沿 mem 轴找相邻档。"""
        env = self._inner._env
        cfg0 = env.space.get_configuration(a0)
        cap = 512 if self._r4 else 1024
        higher, lower = [], []
        for a in range(env.space.n_actions):
            cfg = env.space.get_configuration(a)
            if cfg.core != cfg0.core or cfg.timeout_s != cfg0.timeout_s:
                continue
            if cfg.mem_mb <= cap and cfg.mem_mb > cfg0.mem_mb:
                higher.append(a)
            if cfg.mem_mb < cfg0.mem_mb:
                lower.append(a)
        up = min(higher, key=lambda a: env.space.get_configuration(a).mem_mb) if higher else None
        down = max(lower, key=lambda a: env.space.get_configuration(a).mem_mb) if lower else None
        return up, down

    # ---------- Gym ----------
    def reset(self, *, seed=None, options=None):
        obs, info = self._inner.reset(seed=seed)
        self._last_info = None
        self.last = None
        self.rho_env = 0.0
        self.rho_rss = 0.0
        self.rho_cfg = {}
        self.n_obs = {}
        self.n_env = 0
        self.last_succ = 1.0
        self.last_lat = None
        self.last_base = None
        self.window_idx = 0
        env = self._inner._env
        n = float(env.peek().get("n") or 1.0)
        lam = float(env.peek().get("lam") or 0.0)
        p = self.prior.predict(self.fp.name, n)
        a0 = self._base_action(n, lam, p)
        return self._obs(obs, p, n, lam, a0), info

    def step(self, action):
        self._absorb(self._last_info.get("mean_latency_ms") if self._last_info else None,
                     self._last_info.get("success_rate") if self._last_info else None)
        env = self._inner._env
        n = float(env.peek().get("n") or 1.0)
        lam = float(env.peek().get("lam") or 0.0)
        p = self.prior.predict(self.fp.name, n)
        acts, _ = prior_candidates(self.prior, env, n)
        if self._r4:
            acts = [a for a in acts
                    if env.space.get_configuration(a).mem_mb <= 512]
        a0 = self._base_action(n, lam, p)
        up, down = self._neighbors(a0)
        chosen = a0
        act = int(action)
        if act == 1 and up is not None:
            r_up = env.probe(up)
            if r_up > self._pred_score(a0, n, lam, p) + 0.02:
                chosen = up
        elif act == 2 and down is not None:
            r_dn = env.probe(down)
            if r_dn > self._pred_score(a0, n, lam, p) + 0.02:
                chosen = down
        elif act == 3 and len(acts) > 1:
            cand = next((a for a in acts[1:] if self.n_obs.get(a, 0) == 0), acts[1])
            r_pr = env.probe(cand)
            if r_pr > self._pred_score(a0, n, lam, p) + 0.02:
                chosen = cand
        obs, r, term, trunc, info = self._inner.step(chosen)
        self.last = (chosen, n, lam, self._base_lat(chosen, n, lam, p))
        self._last_info = info
        self.window_idx += 1
        return self._obs(obs, p, n, lam, chosen), float(r), term, trunc, info


class ResidualProbeMultiEnv(gym.Env):
    """训练用：每 episode 随机函数 + 随机 prior 偏差 + 可选 R4。"""

    metadata = {"render_modes": []}

    def __init__(self, profiles=None, prior: Optional[StaticPrior] = None,
                 priors: Optional[dict] = None,
                 variant="static_n", n_levels=3, seed=None, noise="median",
                 sigma_t1=0.4, sigma_multi=0.2, sigma_rss=0.4,
                 strong_prob=0.2, r4_frac=0.25, rss_decay=True):
        self.profiles = [FunctionProfile(p) if isinstance(p, dict) else p
                         for p in (profiles or load_profiles())]
        self.prior = prior
        self.priors = priors
        self.rss_decay = bool(rss_decay)
        self.variant = variant
        self.n_levels = n_levels
        self.noise = noise
        self.sigma_t1 = float(sigma_t1)
        self.sigma_multi = float(sigma_multi)
        self.sigma_rss = float(sigma_rss)
        self.strong_prob = float(strong_prob)
        self.r4_frac = float(r4_frac)
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(4)
        base = len(MaskedEnv(self.profiles[0], variant=variant).idx)
        self.observation_space = spaces.Box(low=-20.0, high=20.0,
                                            shape=(base + PRIOR_FEAT_DIM + RESID_FEAT_DIM,),
                                            dtype=np.float32)
        self._inner: Optional[ResidualProbeEnv] = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        fp = self.profiles[int(self.rng.integers(len(self.profiles)))]
        ep_seed = int(self.rng.integers(1 << 30))
        b_t1 = float(math.exp(self.rng.normal(0.0, self.sigma_t1)))
        b_multi = float(math.exp(self.rng.normal(0.0, self.sigma_multi)))
        b_rss = float(math.exp(self.rng.normal(0.0, self.sigma_rss)))
        if self.rng.random() < self.strong_prob:
            target = int(self.rng.integers(2))
            factor = 0.5 if self.rng.random() < 0.5 else 2.0
            if target == 0:
                b_t1 *= factor
            else:
                b_rss *= factor
        r4 = bool(self.rng.random() < self.r4_frac)
        base_prior = self.priors[fp.name] if self.priors is not None else self.prior
        biased = BiasedPrior(base_prior, b_t1, b_multi, b_rss)
        self._inner = ResidualProbeEnv(
            fp, biased, variant=self.variant, n_levels=self.n_levels,
            seed=ep_seed, noise=self.noise, r4=r4,
            rss_decay=self.rss_decay)
        obs, info = self._inner.reset()
        info.update({"function": fp.name, "r4": r4,
                     "bias": {"t1": b_t1, "multi": b_multi, "rss": b_rss}})
        return obs, info

    def step(self, action):
        return self._inner.step(action)
