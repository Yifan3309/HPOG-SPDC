"""规则式自适应探测基线（M3）。

思路（方向决策 §10）：用静态先验给定候选，再花 `budget` 次在线探测（`env.probe`）
实测挑最优——探测任一档揭示共享 `D_env`，`d_cfg` 只反映被探档。候选**排序贴合已观察失败模式**：
先验低估 rss → 优先向上探 mem 档，其次 core/timeout。

`budget=0` 退化为 `prior_only`（零探测），用于探测预算↔性能曲线。
"""
from faasenv.static_prior import StaticPrior


class RuleProbePolicy:
    def __init__(self, prior: StaticPrior, env, budget: int = 4):
        self.prior = prior
        self.env = env
        self.budget = int(budget)

    def _candidates(self, n: float):
        p = self.prior.predict(self.env.fn.name, n)
        core, mem, to = p.config()
        ordered = [(core, mem, to)]
        # 1) mem 向上（先验低估 rss 是主要失败模式）
        for m in (256, 512, 1024):
            if m != mem:
                ordered.append((core, m, to))
        # 2) mem 向下（避免过度配置）
        for m in (128, 256, 512):
            if m != mem:
                ordered.append((core, m, to))
        # 3) core 变体
        for c in (1, 2, 4):
            if c != core:
                ordered.append((c, mem, to))
        # 4) timeout 向上
        for t in (120, 300, 900):
            if t != to:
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

    def act(self, obs=None, info=None) -> int:
        info = info or {}
        n = info.get("n") or getattr(self.env.fn, "n_lo", 1.0)
        acts = self._candidates(n)
        if self.budget <= 0 or not acts:
            return acts[0]
        best, best_r = acts[0], -1e18
        for a in acts[:self.budget]:
            r = self.env.probe(a)
            if r > best_r:
                best, best_r = a, r
        return best
