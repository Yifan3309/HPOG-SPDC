"""负载 pattern（ENV_SPEC §5）。

乘子公式**逐行对齐 CALO `workload_sources.py::_load_multiplier`**（sine/spike/decay/random），
保证与 CALO 的负载语义可比。到达数 = Poisson(multiplier × 10 × window/15s)。
n 档位轨迹是**我们的扩展**（CALO 的 WorkloadStep 无工作点概念）——
同一函数在不同 n 下需要不同配置，这是 n 进 state 的压力源。
"""

import math
from typing import Optional

PATTERNS = ("sine", "spike", "decay", "random")

_SINE_PERIOD = 20.0  # 步（CALO 对齐）


class WorkloadPattern:
    """λ 乘子轨迹（CALO 对齐）+ 工作点档位轨迹（我们的扩展）。"""

    def __init__(
        self,
        kind: str,
        n_steps: int,
        window_s: float,
        lambda_base: float = 0.5,
        lambda_peak: float = 4.0,
        n_levels: int = 3,
        rng=None,
    ):
        if kind not in PATTERNS:
            raise ValueError(f"未知 pattern: {kind}（可选 {PATTERNS}）")
        self.kind = kind
        self.n_steps = int(n_steps)
        self.window_s = float(window_s)
        self.base_scale = lambda_base * 2.0   # 乘子 1.0 对应的 λ（CALO：×10 每 15s）
        self.n_levels = int(n_levels)
        self.rng = rng

    def load_multiplier(self, t: int) -> float:
        """对齐 CALO `_load_multiplier`（uniform 扰动用同一 rng，保证可复现）。"""
        if self.kind == "sine":
            m = 1.1 + math.sin(2.0 * math.pi * t / _SINE_PERIOD)
        elif self.kind == "spike":
            if t % 15 == 0:
                m = 2.5 + self.rng.uniform(-0.3, 0.3)
            else:
                m = 0.45 + self.rng.uniform(-0.1, 0.1)
        elif self.kind == "decay":
            m = max(0.1, 2.2 - t / 18.0) + self.rng.uniform(-0.1, 0.1)
        else:  # random
            m = float(min(max(self.rng.lognormal(0.0, 0.55), 0.05), 3.0))
        return max(m, 0.05)

    def arrival_rate(self, t: int) -> float:
        """窗口内期望到达数（CALO：multiplier×10 per 15s，按 window 等比缩放）。"""
        m = self.load_multiplier(t)
        return max(0.1, m * 10.0 * self.window_s / 15.0)

    def n_level(self, t: int) -> int:
        """工作点档位（0..n_levels-1）。我们的扩展：n 与 λ 轨迹相关但独立演化。"""
        if self.kind == "sine":
            x = 0.5 + 0.5 * math.sin(2 * math.pi * t / _SINE_PERIOD + math.pi / 3)
        elif self.kind == "spike":
            x = 1.0 if t % 15 == 0 else 0.1
        elif self.kind == "decay":
            x = max(0.0, 1.0 - t / 18.0)
        else:
            x = self.rng.random()
        return min(self.n_levels - 1, int(x * self.n_levels))

    def arrival_times_ms(self, n_req: int) -> list:
        """窗口内到达时刻（均匀铺开；v1 近似，CALO 用 expovariate 过程）。"""
        if n_req <= 0:
            return []
        step_ms = self.window_s * 1000.0 / n_req
        return [i * step_ms for i in range(n_req)]
