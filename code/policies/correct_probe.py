"""SPDC：Static-Prior + Dynamic-Correction（M5 方法本体）。

叙事：**静态做先验，动态做修正**。
  - 先验：`StaticPrior` 给 θ=(t1, multi, rss) 与 σ，据此预测每个配置的 reward。
  - 修正：运行时残差 ρ=obs/pred（log 空间）——
      `ρ_env` 共享（任一配置的历史/探测都能更新），`ρ_cfg(a)` 配置特异（需实测该档）。
  - 触发：残差 z-score > kσ 或 CUSUM 漂移 → 花探测预算；否则零探测。
  - 选档：在**未测过**的配置里按（修正后）预测 reward 排序，实测 top-m 取优。
  - 执行：有探测则取实测最优，否则取修正后预测最优。

`budget=0` 即 `history_correct`（只用免费历史修正，不探测）。
"""
import math
from typing import Optional

import numpy as np

from faasenv.env import REWARD_WEIGHTS, SWITCH_PENALTY
from faasenv.static_prior import StaticPrior

_RHO_CLAMP = 1.5


class SPDCPolicy:
    def __init__(self, prior: StaticPrior, env, budget: int = 2, k_sigma: float = 2.0,
                 beta: float = 0.2, cusum_slack: float = 0.5, cusum_h: float = 4.0,
                 rss_sigma_k: float = 2.0, lat_sigma_k: float = 1.5,
                 verbose: bool = False):
        self.prior = prior
        self.env = env
        self.budget = int(budget)
        self.k_sigma = float(k_sigma)
        self.beta = float(beta)
        self.cusum_slack = float(cusum_slack)
        self.cusum_h = float(cusum_h)
        self.rss_sigma_k = float(rss_sigma_k)
        self.lat_sigma_k = float(lat_sigma_k)
        self.verbose = verbose
        self.rho_env = 0.0
        self.rho_rss = 0.0
        self.rho_cfg = {}
        self.n_obs = {}
        self.n_env = 0
        self.cusum = 0.0
        self.last_z = 0.0
        self.last_succ = 1.0
        self.last_action = None          # 上一步执行的动作
        self._pending = None             # (action, n, lam, base_lat, profile)

    # ---------- 预测 ----------
    def _base_lat(self, a, n, lam, p) -> float:
        cfg = self.env.space.get_configuration(a)
        spd = 1.0 + max(0.0, p.multi - 1.0) * (cfg.core - 1) / 3.0
        svc = p.t1_ms / max(spd, 1e-3)
        ce = self.env.sm.effective_cores(cfg.core, cfg.mem_mb)
        rho = lam * (svc / 1000.0) / max(ce, 0.25)
        wait = svc * rho / max(1.0 - min(rho, 0.95), 0.05) if rho < 1 else 1e5
        return svc + wait

    def _corr_lat(self, a, n, lam, p) -> float:
        f = math.exp(self.rho_env + self.rho_cfg.get(a, 0.0))
        return self._base_lat(a, n, lam, p) * f

    def _score(self, a, n, lam, p, last_cfg) -> float:
        cfg = self.env.space.get_configuration(a)
        lat = self._corr_lat(a, n, lam, p)
        # 上置信界：先验 rss 系统性低估会直接 OOM/早终止 → 用 mean+1.5σ 的 log 上界
        rss = p.rss_mb * math.exp(self.rho_rss) * math.exp(self.rss_sigma_k * p.std.get("log_rss", 0.5))
        if rss > cfg.mem_mb and rss > 0:
            # 梯度惩罚：mem 越大越接近可行（避免全部不可行时退化到最小档）
            return -1e3 - (rss - cfg.mem_mb) / max(cfg.mem_mb, 1)
        to_ms = cfg.timeout_s * 1000.0
        # 超时上界：先验 t1 低估会选过小 timeout → 直接失败；用 mean+1.5σ 判可行
        lat_ucb = lat * math.exp(self.lat_sigma_k * p.std.get("log_t1", 0.5))
        ok = lat_ucb <= to_ms
        billed = min(lat, to_ms)
        cost = self.env.sm.cost_usd(cfg, billed)
        s = (REWARD_WEIGHTS["latency"] * (1.0 - min(billed / 3000.0, 1.0))
             + REWARD_WEIGHTS["cost"] * (1.0 - min(cost / 1e-4, 1.0))
             + REWARD_WEIGHTS["sla"] * (1.0 if (lat < 500.0 and ok) else 0.0)
             + REWARD_WEIGHTS["availability"] * (1.0 if ok else 0.0))
        if last_cfg is not None and cfg.as_tuple() != last_cfg.as_tuple():
            s -= SWITCH_PENALTY
        return s

    def _scores(self, n, lam):
        p = self.prior.predict(self.env.fn.name, n)
        last_cfg = (self.env.space.get_configuration(self.last_action)
                    if self.last_action is not None else None)
        return p, np.array([self._score(a, n, lam, p, last_cfg)
                            for a in range(self.env.space.n_actions)])

    # ---------- 修正 ----------
    def _absorb(self):
        """用上一步真实观测更新 ρ（shared + config-specific）。"""
        if self._pending is None:
            return
        a, n, lam, base, p = self._pending
        obs = float(self.env._hist.get("lat", 0.0) or 0.0)
        succ = float(self.env._hist.get("succ", 1.0) or 1.0)
        if obs <= 1e-6 or base <= 1e-6:
            return
        resid = math.log(max(obs, 1e-3) / max(base, 1e-3))
        self.n_env += 1
        self.rho_env = float(np.clip(self.rho_env + (resid - self.rho_env) / self.n_env,
                                     -_RHO_CLAMP, _RHO_CLAMP))
        cfg_leak = resid - self.rho_env
        self.rho_cfg[a] = float(np.clip(0.7 * self.rho_cfg.get(a, 0.0) + 0.3 * cfg_leak,
                                        -_RHO_CLAMP, _RHO_CLAMP))
        self.n_obs[a] = self.n_obs.get(a, 0) + 1
        # 内存脚印修正：预测不 OOM 但大面积失败 → 上调 rss 修正
        cfg = self.env.space.get_configuration(a)
        pred_rss = p.rss_mb * math.exp(self.rho_rss)
        if succ < 0.5 and pred_rss <= cfg.mem_mb:
            self.rho_rss = float(np.clip(self.rho_rss + 0.3, 0.0, _RHO_CLAMP))
        elif succ > 0.95:
            self.rho_rss = float(np.clip(self.rho_rss * 0.98, 0.0, _RHO_CLAMP))
        # 漂移/失配触发
        sig = max(p.std.get("log_t1", 0.5), 0.2)
        z = abs(resid) / sig
        self.last_z = z
        self.last_succ = succ
        self.cusum = max(0.0, self.cusum + max(0.0, z - self.cusum_slack))
        if self.verbose:
            print(f"    SPDC absorb a={a} obs={obs:.1f} base={base:.1f} resid={resid:+.2f} "
                  f"rho_env={self.rho_env:+.2f} rho_cfg={self.rho_cfg[a]:+.2f} cusum={self.cusum:.1f}")

    def _triggered(self, p) -> bool:
        if self.last_succ < 0.5:
            return True
        if self.last_z > self.k_sigma:
            return True
        if self.cusum >= self.cusum_h:
            self.cusum = 0.0
            return True
        return False

    # ---------- 动作 ----------
    def act(self, obs=None, info=None) -> int:
        info = info or {}
        n = float(info.get("n") or getattr(self.env.fn, "n_lo", 1.0))
        lam = float(info.get("lam") or 0.0)
        self._absorb()
        p, scores = self._scores(n, lam)

        m = self.budget if (self.budget > 0 and self._triggered(p)) else 0
        chosen = int(np.argmax(scores))
        if self.budget > 0 and m == 0 and self.n_obs.get(chosen, 0) == 0:
            m = min(self.budget, 1)          # 首次遇到该配置：至少实测一次
        if m > 0:
            order = np.argsort(scores)[::-1]
            unmeasured = [int(a) for a in order if self.n_obs.get(int(a), 0) == 0]
            cand = (unmeasured if unmeasured else [int(a) for a in order])[:m]
            best, best_r = cand[0], self.env.probe(cand[0])
            for a in cand[1:]:
                r = self.env.probe(a)
                if r > best_r:
                    best, best_r = a, r
            # 迟滞：实测仅显著优于预测最优才切换，避免逐步抖动/换配置惩罚
            if best_r > scores[chosen] + 0.02:
                chosen = best

        self.last_action = chosen
        self._pending = (chosen, n, lam, self._base_lat(chosen, n, lam, p), p)
        return chosen

    def reset_state(self):
        self.rho_env = 0.0
        self.rho_rss = 0.0
        self.rho_cfg = {}
        self.n_obs = {}
        self.n_env = 0
        self.cusum = 0.0
        self.last_action = None
        self._pending = None


class OrderProbePolicy:
    """消融用：固定预算，候选排序 ∈ {prior, random, n_only}，实测取优。"""

    def __init__(self, prior: StaticPrior, env, budget: int = 4, order: str = "prior", seed: int = 0):
        self.prior = prior
        self.env = env
        self.budget = int(budget)
        self.order = order
        self.rng = np.random.default_rng(seed)
        self._n_candidates = None

    def _order(self, n):
        N = self.env.space.n_actions
        if self.order == "random":
            a = list(range(N))
            self.rng.shuffle(a)
            return a
        if self.order == "n_only":
            # 仅用负载 n 的启发式（不含 HPOG）
            lv = 0 if n < 100 else (1 if n < 1000 else (2 if n < 10000 else 3))
            core = [1, 2, 2, 4][lv]
            mem = [128, 256, 512, 1024][lv]
            to = [60, 60, 120, 300][lv]
            ordered = [(core, mem, to)]
            for m in (256, 512, 1024, 128):
                ordered.append((core, m, to))
            for t in (120, 300, 900):
                ordered.append((core, mem, t))
            seen, acts = set(), []
            for cc in ordered:
                if cc in seen:
                    continue
                seen.add(cc)
                try:
                    acts.append(self.env.space.get_action_id(*cc))
                except KeyError:
                    pass
            return acts
        # prior
        from faasenv.probe_adapter import prior_candidates
        acts, _ = prior_candidates(self.prior, self.env, n)
        return acts

    def act(self, obs=None, info=None) -> int:
        info = info or {}
        n = float(info.get("n") or getattr(self.env.fn, "n_lo", 1.0))
        acts = self._order(n)
        if self.budget <= 0 or not acts:
            return acts[0]
        best, best_r = acts[0], self.env.probe(acts[0])
        for a in acts[1:self.budget]:
            r = self.env.probe(a)
            if r > best_r:
                best, best_r = a, r
        return best
