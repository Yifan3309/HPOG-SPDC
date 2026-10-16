"""单函数资源供给仿真环境（ENV_SPEC §1/§3/§4/§5）。

接口形态参考 FaaSTrainGym 的 obs/act/reward 可插拔思想，但内核是
simfaas 式时间推进状态机（InstancePool），延迟来自 ServiceModel。
不依赖 gymnasium（v1 纯 stdlib+numpy），v2 提供 Gymnasium 适配器。
"""

import math
from typing import Dict, Optional

import numpy as np

from .action_space import CONFIG, ActionSpace, Configuration
from .instance import InstancePool, Request, StepResult
from .service_model import FunctionProfile, ServiceModel
from .workloads import PATTERNS, WorkloadPattern

# state 维度（ENV_SPEC §4：5+4+1+3+5+8 = 26）
STATIC_DIM, DYN_DIM, OP_DIM, LOAD_DIM, HIST_DIM, CFG_DIM = 5, 4, 1, 3, 5, 8
OBS_DIM = STATIC_DIM + DYN_DIM + OP_DIM + LOAD_DIM + HIST_DIM + CFG_DIM

N_STEPS = 64
WINDOW_S = 5.0
SLO_MS = 500.0
REWARD_WEIGHTS = {"latency": 0.5, "cost": 0.375, "sla": 0.125}  # CALO 多目标式去 carbon 归一
SWITCH_PENALTY = 0.05      # 对齐 CALO dynamic_environment.py
ADAPTATION_PENALTY = 0.05  # 对齐 CALO


class ServerlessProvisioningEnv:
    """单函数细粒度资源供给 env：state=[static⊕dynamic⊕n⊕load⊕history⊕cfg]。"""

    def __init__(
        self,
        fn: FunctionProfile,
        service_model: ServiceModel,
        action_space: ActionSpace = None,
        n_levels: int = 3,
        lambda_base: float = 0.5,
        lambda_peak: float = 4.0,
        seed: Optional[int] = None,
    ):
        self.fn = fn
        self.sm = service_model
        self.space = action_space or CONFIG
        self.n_levels = n_levels
        self.lambda_base = lambda_base
        self.lambda_peak = lambda_peak
        self.rng = np.random.default_rng(seed)
        self.obs_dim = OBS_DIM
        self.n_actions = self.space.n_actions
        self._t = 0
        self._pool = InstancePool(warm_ttl_s=self.sm.warm_ttl_s)
        self._last_action: Optional[int] = None
        self._lam_hist = [0.0, 0.0]
        self._hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0, "cold": 0.0, "var": 0.0}
        self._shift_pending = 0
        self._pattern: Optional[WorkloadPattern] = None

    # ---------- 工作点映射 ----------
    def n_for_level(self, level: int) -> float:
        """档位 → 名义 n（对数域在 [n_lo, n_hi] 内插值）。"""
        levels = max(self.n_levels, 2)
        w = level / (levels - 1)
        return math.exp(math.log(self.fn.n_lo) + w * (math.log(self.fn.n_hi) - math.log(self.fn.n_lo)))

    # ---------- 轨迹预计算（reset 时一次抽样；peek 无副作用，供 greedy 决策）----------
    def _precompute(self) -> None:
        self._lam_seq, self._level_seq, self._arr_seq = [], [], []
        for t in range(N_STEPS):
            lam = self._pattern.arrival_rate(t)
            level = self._pattern.n_level(t)
            arrivals = int(self.rng.poisson(lam * WINDOW_S))
            self._lam_seq.append(lam)
            self._level_seq.append(level)
            self._arr_seq.append(arrivals)

    def peek(self) -> Dict:
        """当前步的决策时可见量（n / 到达率）——元数据可见性，合法。"""
        t = self._t
        return {
            "lam": self._lam_seq[t],
            "n": self.n_for_level(self._level_seq[t]),
            "arrivals": self._arr_seq[t],
        }

    # ---------- state ----------
    def _obs(self, n: float, lam: float) -> np.ndarray:
        f = self.fn
        spd4 = f.ops[0].t1_ms / f.ops[0].t4_ms if f.ops[0].t4_ms > 0 else 1.0
        static = [
            min(f.ops[0].t1_ms / 2000.0, 2.0),
            min(spd4 / 4.0, 1.5),
            min(max(f.rss_mb(n), 0.0) / 512.0, 4.0),
            min(f.init_ms / 1000.0, 3.0),
            min(max(o.alpha_time for o in f.ops) / 4.0, 1.0),
        ]
        level_idx = min(self.n_levels - 1, max(0, int(
            (math.log(n) - math.log(f.n_lo)) / max(math.log(f.n_hi) - math.log(f.n_lo), 1e-9) * self.n_levels)))
        dyn = [1.0 if i == level_idx else 0.0 for i in range(3)] + [float(f.mem_growth_flag())]
        op = [math.log(n) / math.log(4096.0)]
        trend = (lam - self._lam_hist[-1]) / max(self._lam_hist[-1], 0.1)
        load = [min(lam / 5.0, 2.0), float(np.clip(trend, -2, 2)), float(lam > self.lambda_peak * 0.8)]
        hist = [
            min(self._hist["lat"] / 3000.0, 1.5),
            min(self._hist["cost"] * 1e4, 2.0),
            self._hist["succ"],
            self._hist["cold"],
            min(self._hist["var"] / 1e6, 2.0),
        ]
        cfg = self.space.get_configuration(self._last_action) if self._last_action is not None \
            else self.space.get_configuration(0)
        cfgv = [1.0 if cfg.core == c else 0.0 for c in self.space.core_options] \
            + [1.0 if cfg.mem_mb == m else 0.0 for m in self.space.mem_options] \
            + [math.log(cfg.timeout_s) / math.log(900)]
        return np.asarray(static + dyn + op + load + hist + cfgv, dtype=np.float32)

    # ---------- 接口 ----------
    def reset(self, seed: Optional[int] = None, pattern: Optional[str] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        kind = pattern or PATTERNS[int(self.rng.integers(len(PATTERNS)))]
        self._pattern = WorkloadPattern(
            kind, N_STEPS, WINDOW_S, self.lambda_base, self.lambda_peak,
            self.n_levels, rng=self.rng,
        )
        self._precompute()
        self._t = 0
        self._pool = InstancePool(warm_ttl_s=self.sm.warm_ttl_s)
        self._last_action = None
        self._lam_hist = [0.0, 0.0]
        self._hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0, "cold": 0.0, "var": 0.0}
        self._shift_pending = 0
        # 复用预计算轨迹的第 0 步（不重复消耗 rng；obs 与 step 一致）
        lam = self._lam_seq[0]
        n = self.n_for_level(self._level_seq[0])
        return self._obs(n, lam), {"pattern": kind, "n_steps": N_STEPS}

    def step(self, action: int):
        cfg: Configuration = self.space.get_configuration(int(action))
        t = self._t
        lam = self._lam_seq[t]
        level = self._level_seq[t]
        n = self.n_for_level(level)

        arrivals = self._arr_seq[t]
        c_eff = self.sm.effective_cores(cfg.core, cfg.mem_mb)
        service = self.sm.service_ms(self.fn, cfg, n)
        rss = self.sm.rss_mb(self.fn, n)
        oom = rss > cfg.mem_mb and rss > 0

        timeout_ms = cfg.timeout_s * 1000.0
        init_ms = self.sm.cold_init_ms(self.fn)
        arrival_times = self._pattern.arrival_times_ms(arrivals)
        reqs = [Request(service, init_ms, timeout_ms, a) for a in arrival_times]
        if oom:
            # OOM：容器无法启动，实例池不变；请求按平台语义以超时计费
            res = StepResult()
            res.n_req = arrivals
            res.n_fail = arrivals
            res.latencies_ms = [timeout_ms] * arrivals
            res.billed_ms = [timeout_ms] * arrivals
        else:
            res = self._pool.process(cfg.as_tuple(), c_eff, reqs)
        res.cost_usd = sum(self.sm.cost_usd(cfg, b) for b in res.billed_ms)
        self._pool.advance(WINDOW_S)

        # ---- 奖励（ENV_SPEC §5，CALO 对齐）----
        lat_cap = [min(l, timeout_ms) for l in res.latencies_ms]
        # 空步（无请求）：无延迟无成本，按满分处理（到达是外生的，不可被策略操纵）
        mean_lat = sum(lat_cap) / len(lat_cap) if lat_cap else 0.0
        p95 = res.p95_latency_ms if lat_cap else 0.0
        cost_per_req = res.cost_usd / res.n_req if res.n_req else 0.0
        latency_score = 1.0 - min(mean_lat / 3000.0, 1.0)
        cost_score = 1.0 - min(cost_per_req / 1e-4, 1.0)
        sla_score = 1.0 if (p95 < SLO_MS and res.success_rate > 0.5) else 0.0
        reward = (
            REWARD_WEIGHTS["latency"] * latency_score
            + REWARD_WEIGHTS["cost"] * cost_score
            + REWARD_WEIGHTS["sla"] * sla_score
            - 1.0  # CALO 多目标包装器的基准偏移
        )
        if self._last_action is not None and int(action) != self._last_action:
            reward -= SWITCH_PENALTY
        # adaptation：负载突变后连续 2 步未调整
        lam_prev = self._lam_hist[-1]
        if lam_prev > 0 and abs(lam - lam_prev) / max(lam_prev, 0.1) > 0.5:
            self._shift_pending = 2
        if self._shift_pending > 0:
            self._shift_pending -= 1
            if self._last_action is not None and int(action) == self._last_action:
                reward -= ADAPTATION_PENALTY

        # ---- history / 状态推进 ----
        if lat_cap:
            var = sum((l - mean_lat) ** 2 for l in lat_cap) / len(lat_cap)
            self._hist = {
                "lat": mean_lat, "cost": cost_per_req,
                "succ": res.success_rate, "cold": res.cold_rate, "var": var,
            }
        self._lam_hist = [self._lam_hist[-1], lam]
        self._last_action = int(action)
        self._t += 1

        truncated = self._t >= N_STEPS
        terminated = (res.n_req > 0 and res.success_rate <= 0.0)  # 对齐 CALO
        obs = self._obs(n, lam)
        info = {
            "step": t, "pattern": self._pattern.kind, "lam": lam, "n": n,
            "arrivals": arrivals, "action": int(action), "config": str(cfg),
            "c_eff": c_eff, "rss_mb": rss, "oom": oom,
            "mean_latency_ms": mean_lat, "p95_latency_ms": p95,
            "success_rate": res.success_rate, "cold_rate": res.cold_rate,
            "cost_usd": res.cost_usd, "reward": reward,
            "latency_score": latency_score, "cost_score": cost_score, "sla_score": sla_score,
        }
        return obs, reward, terminated, truncated, info

    # ---------- 快照 / 回滚（oracle 用；rng 状态一并保存保证可复现）----------
    def snapshot(self) -> dict:
        return {
            "t": self._t,
            "pool": (self._pool.now_s, self._pool.last_departure_s, self._pool.config_signature),
            "last_action": self._last_action,
            "lam_hist": list(self._lam_hist),
            "hist": dict(self._hist),
            "shift_pending": self._shift_pending,
            "rng_state": self.rng.bit_generator.state,
        }

    def restore(self, snap: dict) -> None:
        self._t = snap["t"]
        now_s, last_departure_s, sig = snap["pool"]
        self._pool.now_s = now_s
        self._pool.last_departure_s = last_departure_s
        self._pool.config_signature = sig
        self._last_action = snap["last_action"]
        self._lam_hist = list(snap["lam_hist"])
        self._hist = dict(snap["hist"])
        self._shift_pending = snap["shift_pending"]
        self.rng.bit_generator.state = snap["rng_state"]
