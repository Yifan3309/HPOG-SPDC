"""静态先验策略（M2）：每步用 (HPOG, n) 预测粗粒度画像 → (core, mem, timeout)。

零探测（`probes=0`），作为"仅静态先验"下界；与 `static_only`(RL 通道) 区分：
后者用 static 通道**学习**动作，本策略用**显式解码**的画像规则。
"""
from faasenv.static_prior import StaticPrior


class PriorPolicy:
    def __init__(self, prior: StaticPrior, env):
        self.prior = prior
        self.env = env
        self._cache = {}

    def act(self, obs, info=None) -> int:
        info = info or {}
        n = info.get("n") or getattr(self.env.fn, "n_lo", 1.0)
        prof = self.prior.predict(self.env.fn.name, n)
        core, mem, timeout = prof.config()
        return self.env.space.get_action_id(core, mem, timeout)
