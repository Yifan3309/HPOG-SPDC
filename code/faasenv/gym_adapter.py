"""Gymnasium 适配器 + 特征变体（Try-1 gate）。

仅在 **mamba/.venv-gate 环境**（gymnasium/SB3/torch）下可导入；faasenv 内核仍只依赖 numpy。

Try-1 变体（特征块掩码/切片）——正交可识别，公共块恒有 `hist`+`cfg`：
    load_only   = load + hist + cfg
    static_only = static(HPOG) + load + hist + cfg
    n_only      = op(log n) + load + hist + cfg
    static_n    = static + op + load + hist + cfg   （=完整 state）
块切分见 env.py：static[0:31] op[31:32] load[32:35] hist[35:40] cfg[40:48]。
"""
from typing import List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .action_space import CONFIG
from .env import ServerlessProvisioningEnv
from .hpog_encoder import STATIC_DIM
from .profiles import load_profiles
from .service_model import FunctionProfile, ServiceModel

_S = STATIC_DIM                       # 31
_BLOCKS = {"static": (0, _S), "op": (_S, _S + 1),
           "load": (_S + 1, _S + 4), "hist": (_S + 4, _S + 9), "cfg": (_S + 9, _S + 17)}

VARIANTS = {
    "load_only": ["load", "hist", "cfg"],
    "static_only": ["static", "load", "hist", "cfg"],
    "n_only": ["op", "load", "hist", "cfg"],
    "static_n": ["static", "op", "load", "hist", "cfg"],
}
BASELINE_VARIANTS = ["load_only", "static_only", "n_only"]


def block_indices(variant: str) -> List[int]:
    idx: List[int] = []
    for b in VARIANTS[variant]:
        lo, hi = _BLOCKS[b]
        idx.extend(range(lo, hi))
    return idx


class MaskedEnv(gym.Env):
    """单函数 env + 特征掩码。`fixed_*` 用于确定性评估。"""

    metadata = {"render_modes": []}

    def __init__(self, profile, variant="joint", n_levels=3, seed=None,
                 fixed_pattern=None, episode_seed=None, noise="median",
                 n_steps=None, cfg_noise_scale=1.0,
                 mem_cap_at_step=None, mem_cap_mb=None, max_consec_fail=1):
        self.fp = profile if isinstance(profile, FunctionProfile) else FunctionProfile(profile)
        self.variant = variant
        self.idx = block_indices(variant)
        self.n_levels = n_levels
        self.fixed_pattern = fixed_pattern
        self.noise = noise
        self.n_steps = n_steps
        self.cfg_noise_scale = cfg_noise_scale
        self.mem_cap_at_step = mem_cap_at_step
        self.mem_cap_mb = mem_cap_mb
        self.max_consec_fail = max_consec_fail
        self.sm = ServiceModel({self.fp.name: self.fp})
        self._seed = seed
        self._episode_seed = episode_seed
        self.action_space = spaces.Discrete(CONFIG.n_actions)
        self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                            shape=(len(self.idx),), dtype=np.float32)
        self._env: Optional[ServerlessProvisioningEnv] = None

    def _mask(self, obs):
        return np.asarray(obs, dtype=np.float32)[self.idx]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._seed = seed
        self._env = ServerlessProvisioningEnv(self.fp, self.sm, CONFIG,
                                              n_levels=self.n_levels, seed=self._seed,
                                              noise=self.noise, n_steps=self.n_steps,
                                              cfg_noise_scale=self.cfg_noise_scale,
                                              mem_cap_at_step=self.mem_cap_at_step,
                                              mem_cap_mb=self.mem_cap_mb,
                                              max_consec_fail=self.max_consec_fail)
        obs, info = self._env.reset(seed=self._episode_seed, pattern=self.fixed_pattern)
        return self._mask(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self._env.step(action)
        return self._mask(obs), float(r), term, trunc, info


class MultiFunctionEnv(gym.Env):
    """训练用：每个 episode 从函数池里随机选一个（策略由 static 块条件化）。"""

    metadata = {"render_modes": []}

    def __init__(self, profiles=None, variant="joint", n_levels=3, seed=None, noise="median",
                 n_steps=None, cfg_noise_scale=1.0):
        self.profiles = [FunctionProfile(p) if isinstance(p, dict) else p
                         for p in (profiles or load_profiles())]
        self.variant = variant
        self.idx = block_indices(variant)
        self.n_levels = n_levels
        self.noise = noise
        self.n_steps = n_steps
        self.cfg_noise_scale = cfg_noise_scale
        self.mem_cap_at_step = mem_cap_at_step
        self.mem_cap_mb = mem_cap_mb
        self.max_consec_fail = max_consec_fail
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(CONFIG.n_actions)
        self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                            shape=(len(self.idx),), dtype=np.float32)
        self._inner: Optional[MaskedEnv] = None

    def _mask(self, obs):
        return np.asarray(obs, dtype=np.float32)[self.idx]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        fp = self.profiles[int(self.rng.integers(len(self.profiles)))]
        ep_seed = int(self.rng.integers(1 << 30))
        self._inner = MaskedEnv(fp, self.variant, self.n_levels, seed=ep_seed, noise=self.noise,
                                n_steps=self.n_steps, cfg_noise_scale=self.cfg_noise_scale)
        obs, info = self._inner.reset()
        info["function"] = fp.name
        return obs, info

    def step(self, action):
        return self._inner.step(action)
