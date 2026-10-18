"""Online Bayesian Optimization 基线（GP-EI）——Try-1 的"在线探测"对照。

动机：论文卖点是"零探测、看代码结构"。BO 代表**在线探测派**（Paragon/StepConf 家族）：
每步用真实探测（`env.probe`）在 48 档里做 GP-EI 搜索。**输入仅决策时可见的 (n, lam)**，
不含 static 特征（若加 static 即为"特征增强 BO"，本类不启用）。

计费：每个探测累计 `env.PROBE_PENALTY`，由下一个真实 step 从 reward 扣除，
故 BO 的 reward 已含探测成本；PPO 0 探测不受影响。探测次数记入 metrics。

机制复用 `code/sim/run_bayesopt.py` 的 GP-EI（sklearn GP + Matern + EI）。
"""
from typing import Optional

import warnings

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as Ck
from sklearn.gaussian_process.kernels import Matern

warnings.filterwarnings("ignore", category=ConvergenceWarning)


class BOPolicy:
    def __init__(self, env, budget: int = 8, n_init: int = 3, seed: int = 0,
                 warmstart: bool = False):
        self.env = env
        self.n_actions = env.space.n_actions
        self.budget = max(1, min(budget, self.n_actions))
        self.n_init = max(1, min(n_init, self.budget))
        self.rng = np.random.RandomState(seed)
        self.warmstart = warmstart
        self._last_ctx = None
        self._last_action = None
        # 配置编码（48 × 3）
        cfgs = [env.space.get_configuration(a) for a in range(self.n_actions)]
        self.cfg_feat = np.array([[c.core / 4.0, c.mem_mb / 1024.0,
                                   np.log(c.timeout_s) / np.log(900)] for c in cfgs], float)

    def _ctx(self, info) -> np.ndarray:
        n = float(info.get("n") or 1.0)
        lam = float(info.get("lam") or 0.0)
        return np.array([np.log(max(n, 1.0)) / np.log(4096.0), min(lam / 5.0, 2.0)])

    def act(self, obs=None, info=None) -> int:
        info = info or {}
        ctx = self._ctx(info)
        if self.warmstart and self._last_ctx is not None and self._last_action is not None:
            if np.allclose(ctx, self._last_ctx, atol=1e-6):
                return self._last_action

        Xg = np.hstack([self.cfg_feat, np.tile(ctx, (self.n_actions, 1))])   # 48 × 5
        acts, X, y = [], [], []
        for idx in self.rng.choice(self.n_actions, size=self.n_init, replace=False):
            a = int(idx); acts.append(a); X.append(Xg[a]); y.append(self.env.probe(a))

        while len(X) < self.budget:
            gp = GaussianProcessRegressor(kernel=Ck(1.0) * Matern(nu=2.5),
                                          normalize_y=True, alpha=1e-6, random_state=0)
            gp.fit(np.array(X), np.array(y))
            mu, sd = gp.predict(Xg, return_std=True)
            sd = np.maximum(sd, 1e-9)
            best = max(y)
            z = (mu - best) / sd
            ei = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)          # 最大化 EI
            cand = [i for i in np.argsort(ei)[::-1] if int(i) not in acts]
            if not cand:
                break
            a = int(cand[0]); acts.append(a); X.append(Xg[a]); y.append(self.env.probe(a))

        action = int(acts[int(np.argmax(y))])       # 实测最优
        self._last_ctx = ctx
        self._last_action = action
        return action
