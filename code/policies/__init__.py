"""基线策略（ENV_SPEC §8）。接口：act(obs, info) -> action_id。

v1 冒烟只验跑通不判胜负；PPO（SB3）v2 接入，放 code/policies/ppo_policy.py。
oracle v1 = 用 env 内部模型逐步枚举（弱版）；v2 换全 episode rollout。
"""

import random
from typing import Optional


class RandomPolicy:
    def __init__(self, n_actions: int, seed: Optional[int] = None):
        self.n_actions = n_actions
        self.rng = random.Random(seed)

    def act(self, obs, info=None) -> int:
        return self.rng.randrange(self.n_actions)


class StaticPolicy:
    """恒定配置（Provider Default / AlwaysMax 等退化基线）。"""

    def __init__(self, action_id: int):
        self.action_id = int(action_id)

    def act(self, obs, info=None) -> int:
        return self.action_id


class GreedyPolicy:
    """1 步贪心：用 env 暴露的评分函数在 48 档里挑当前步最优。

    评分使用 ServiceModel 的解析预期（不含排队/冷启动细节），
    与 Oracle 的区别：Oracle 用 env 全步进评估（含 pool 状态）。
    """

    def __init__(self, env):
        self.env = env

    def act(self, obs, info=None) -> int:
        info = info or {}
        n = info.get("n") or self.env.fn.n_lo
        lam = info.get("lam", 0.0)
        best, best_score = 0, -1e18
        for a in range(self.env.space.n_actions):
            cfg = self.env.space.get_configuration(a)
            s = self._score(cfg, n, lam)
            if s > best_score:
                best, best_score = a, s
        return best

    def _score(self, cfg, n: float, lam: float) -> float:
        sm = self.env.sm
        c_eff = sm.effective_cores(cfg.core, cfg.mem_mb)
        service = sm.service_ms(self.env.fn, cfg, n)
        # 队列近似：λ·s 与 c_eff 的利用率惩罚（M/M/1 风格，粗粒度即可）
        rho = lam * (service / 1000.0) / max(c_eff, 0.25)
        wait = service * rho / max(1.0 - min(rho, 0.95), 0.05) if rho < 1 else 1e5
        lat = service + wait
        rss = sm.rss_mb(self.env.fn, n)
        if rss > cfg.mem_mb and rss > 0:
            return -1e6
        timeout_ms = cfg.timeout_s * 1000.0
        ok = lat <= timeout_ms
        billed = min(lat, timeout_ms)
        cost = sm.cost_usd(cfg, billed)
        lat_score = 1.0 - min(billed / 3000.0, 1.0)
        cost_score = 1.0 - min(cost / 1e-4, 1.0)
        sla = 1.0 if (billed < 500.0 and ok) else 0.0
        avail = 1.0 if ok else 0.0
        from faasenv.env import REWARD_WEIGHTS, SWITCH_PENALTY
        s = (REWARD_WEIGHTS["latency"] * lat_score + REWARD_WEIGHTS["cost"] * cost_score
             + REWARD_WEIGHTS["sla"] * sla + REWARD_WEIGHTS["availability"] * avail)
        if self.env._last_action is not None and self.env.space.get_configuration(
                self.env._last_action).as_tuple() != cfg.as_tuple():
            s -= SWITCH_PENALTY
        return s


class OraclePolicy:
    """v1 弱 oracle：每步用 env 真实 step 逐步试评估 48 档，取最优。

    需要 env 支持快照/回滚（env.snapshot() / env.restore()）。
    v2 升级为全 episode rollout oracle。
    """

    def __init__(self, env):
        self.env = env

    def act(self, obs, info=None) -> int:
        # 经 env.probe 枚举（与 BO 同口径：探测计数并计成本）。
        best, best_r = 0, -1e18
        for a in range(self.env.space.n_actions):
            r = self.env.probe(a)
            if r > best_r:
                best, best_r = a, r
        return best
