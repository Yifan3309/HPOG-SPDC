"""服务时间模型（ENV_SPEC §3，v1 = 查表 + 插值 + n^alpha 缩放）。

n^alpha 缩放形式借用 CALO `service_model.py`（其 alpha 为我们历史实测）。
升级路线：v2 用 LightGBM 重校准替换查表（误差 gate warm ≤ 13.9%）。
"""

import math
from typing import Dict, Optional

from .action_space import Configuration

MEM_SHARE_MB_PER_CORE = 512  # OpenWhisk CPU 份额映射：每 512MB ≈ 1 核（ENV_SPEC §1）
MEM_SHARE_MIN = 0.25         # mem=128MB 时份额下限


def _log_interp_t(c: int, t1: float, t2: Optional[float], t4: float) -> float:
    """核内对数插值：优先实测点，t2 缺失时用 Amdahl 对数形式。"""
    if c <= 1:
        return t1
    if c >= 4:
        return t4
    if t2 is not None and t2 > 0:
        # log-linear between (1,t1),(2,t2),(4,t4)
        if c <= 2:
            w = (math.log(c) - math.log(1)) / (math.log(2) - math.log(1))
            return t1 * (t2 / t1) ** w
        w = (math.log(c) - math.log(2)) / (math.log(4) - math.log(2))
        return t2 * (t4 / t2) ** w
    # 纯 Amdahl 对数插值 spd(c)=1+(spd4-1)·log(c)/log(4)
    spd4 = t1 / t4 if t4 > 0 else 1.0
    spd = 1.0 + (spd4 - 1.0) * (math.log(c) / math.log(4))
    return t1 / spd


class OpProfile:
    """一个工作点的实测画像。"""

    def __init__(self, d: dict):
        self.op = d["op"]
        self.n = int(d["n"])
        self.t1_ms = float(d["t1_ms"])
        self.t2_ms = d.get("t2_ms")
        self.t4_ms = float(d["t4_ms"])
        self.rss1_mb = float(d.get("rss1_mb") or 0.0)
        self.rss4_mb = float(d.get("rss4_mb") or 0.0)
        self.alpha_time = float(d.get("alpha_time", 1.0))
        self.alpha_mem = float(d.get("alpha_mem", 1.0))


class FunctionProfile:
    """一个函数的标定画像（≥2 工作点）。"""

    def __init__(self, d: dict):
        self.name = d["name"]
        self.corpus = d["corpus"]
        self.init_ms = float(d["init_ms"])
        self.init_source = d.get("init_source", "unknown")
        self.protocol = d.get("protocol", "unknown")
        self.ops = sorted((OpProfile(o) for o in d["ops"]), key=lambda o: o.n)

    @property
    def n_lo(self) -> int:
        return self.ops[0].n

    @property
    def n_hi(self) -> int:
        return self.ops[-1].n

    def _bracket(self, n: float):
        """定位 n 相邻的两个实测工作点（外推时取端点）。"""
        if n <= self.ops[0].n:
            return self.ops[0], self.ops[0]
        if n >= self.ops[-1].n:
            return self.ops[-1], self.ops[-1]
        for a, b in zip(self.ops, self.ops[1:]):
            if a.n <= n <= b.n:
                return a, b
        return self.ops[0], self.ops[-1]

    def t_base_ms(self, n: float) -> float:
        """t1(n)：内部点跨实测工作点 log 插值；仅外推时按 (n/n0)^alpha_time 缩放。"""
        a, b = self._bracket(n)
        if a.n != b.n:
            w = (math.log(n) - math.log(a.n)) / (math.log(b.n) - math.log(a.n))
            return a.t1_ms * (b.t1_ms / a.t1_ms) ** w
        base = a.t1_ms
        if a.alpha_time and n != a.n:                      # 外推（bracket 夹到端点）
            base *= (n / a.n) ** max(a.alpha_time, 0.0)
        return base

    def t_service_ms(self, core: int, n: float) -> float:
        """多核服务时间 t(core, n)（不含 mem 节流 / cold init）。

        内部点：对 t1/t2/t4 分别 log 插值（避免与 alpha 缩放双重计数）；
        外推点（n 出 [n_lo, n_hi]）：端点值 × (n/n0)^alpha_time（对齐 CALO）。
        """
        a, b = self._bracket(n)
        if a.n == b.n:                                     # 端点 / 外推
            t = _log_interp_t(core, a.t1_ms, a.t2_ms, a.t4_ms)
            if a.alpha_time and n != a.n:
                t *= (n / a.n) ** max(a.alpha_time, 0.0)
            return max(t, 1e-3)
        w = math.log(n / a.n) / math.log(b.n / a.n)
        t1 = a.t1_ms * (b.t1_ms / a.t1_ms) ** w
        t4 = a.t4_ms * (b.t4_ms / a.t4_ms) ** w
        t2 = None
        if a.t2_ms and b.t2_ms and a.t2_ms > 0:
            t2 = a.t2_ms * (b.t2_ms / a.t2_ms) ** w
        return max(_log_interp_t(core, t1, t2, t4), 1e-3)

    def rss_mb(self, n: float) -> float:
        """rss(n)：内部点 log 插值；仅外推时按 (n/n0)^alpha_mem 缩放。"""
        a, b = self._bracket(n)
        if a.rss4_mb <= 0:
            return 0.0
        if a.n != b.n:
            w = (math.log(n) - math.log(a.n)) / (math.log(b.n) - math.log(a.n))
            if b.rss4_mb > 0:
                return a.rss4_mb * (b.rss4_mb / a.rss4_mb) ** w
            return a.rss4_mb
        rss = a.rss4_mb
        if a.alpha_mem and n != a.n:                       # 外推
            rss *= (n / a.n) ** max(a.alpha_mem, 0.0)
        return rss

    def mem_growth_flag(self) -> int:
        """内存增长敏感标志：最大工作点 rss 是最小的 3 倍以上。"""
        rs = [o.rss4_mb for o in self.ops if o.rss4_mb > 0]
        if len(rs) < 2:
            return 0
        return int(max(rs) / max(min(rs), 1e-6) >= 3.0)


class ServiceModel:
    """给定 (函数, 配置, n) 的延迟 / 失败 / 成本判定。"""

    def __init__(self, profiles: Dict[str, FunctionProfile], warm_ttl_s: float = 600.0):
        self.profiles = profiles
        self.warm_ttl_s = float(warm_ttl_s)

    def effective_cores(self, core: int, mem_mb: int) -> float:
        """CPU 份额节流：c_eff = min(core, mem/512)，下限 0.25。"""
        share = max(mem_mb / MEM_SHARE_MB_PER_CORE, MEM_SHARE_MIN)
        return min(float(core), share)

    def service_ms(self, fn: FunctionProfile, cfg: Configuration, n: float) -> float:
        """单请求服务时间（含 mem 节流，不含 cold init / 排队）。

        亚核语义：c_eff<1 时 CPU 份额只分到 c_eff 个核的算力，
        计算部分放慢 1/c_eff 倍（0.25 份额 ≈ 4× 慢），超时/OOM 自然兜底。
        """
        c_eff = self.effective_cores(cfg.core, cfg.mem_mb)
        if c_eff <= 1.0:
            return fn.t_service_ms(1, n) / c_eff
        if c_eff >= 4.0:
            return fn.t_service_ms(4, n)
        lo, hi = int(c_eff), int(c_eff) + 1
        w = c_eff - lo
        t_lo = fn.t_service_ms(lo, n)
        t_hi = fn.t_service_ms(hi, n)
        return t_lo * (t_hi / t_lo) ** w

    def rss_mb(self, fn: FunctionProfile, n: float) -> float:
        return fn.rss_mb(n)

    def cold_init_ms(self, fn: FunctionProfile) -> float:
        return fn.init_ms

    def cost_usd(self, cfg: Configuration, latency_ms: float) -> float:
        """Lambda 式 GB·s 计费（对齐 CALO `_estimate_cost`，x64 价）。"""
        gb = cfg.mem_mb / 1024.0
        seconds = min(latency_ms, cfg.timeout_s * 1000.0) / 1000.0
        return gb * seconds * 0.0000166667 + 0.0000002
