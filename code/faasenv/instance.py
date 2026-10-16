"""单实例生命周期状态机（ENV_SPEC §5）。

冷启动阻塞语义**对齐 simfaas `ParFunctionInstance.arrival_transition`**：
cold 期间到达的请求从 max(arrival, cold_end) 开始处理（departure = cold_end + warm service）。
窗口批处理形态对齐 CALO `environment.py::simulate_batch`（到达时刻 + 服务时间 → 延迟批）。
配置切换 → 实例重建（我们的扩展，冷启动非平稳性来源之一）。
"""

from typing import List, Optional, Tuple


class Request:
    __slots__ = ("service_ms", "init_ms", "timeout_ms", "arrival_ms")

    def __init__(self, service_ms: float, init_ms: float, timeout_ms: float, arrival_ms: float = 0.0):
        self.service_ms = service_ms
        self.init_ms = init_ms
        self.timeout_ms = timeout_ms
        self.arrival_ms = arrival_ms


class StepResult:
    """一个窗口步的聚合结果。"""

    def __init__(self):
        self.n_req = 0
        self.n_fail = 0
        self.n_cold = 0
        self.latencies_ms: List[float] = []
        self.billed_ms: List[float] = []
        self.cost_usd = 0.0

    @property
    def success_rate(self) -> float:
        return (self.n_req - self.n_fail) / self.n_req if self.n_req else 1.0

    @property
    def cold_rate(self) -> float:
        return self.n_cold / self.n_req if self.n_req else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        xs = sorted(self.latencies_ms)
        k = max(0, min(len(xs) - 1, int(round(0.95 * (len(xs) - 1)))))
        return xs[k]


class InstancePool:
    """单实例池：c_eff 个并发槽，TTL 过期回收，配置切换重建。

    TTL 语义对齐 CALO/simfaas：termination = last_departure + threshold。
    """

    def __init__(self, warm_ttl_s: float = 600.0):
        self.warm_ttl_s = float(warm_ttl_s)
        self.now_s = 0.0
        self.last_departure_s: float = -1e12
        self.config_signature: Optional[Tuple[int, int, int]] = None

    def _warm(self) -> bool:
        return (
            self.config_signature is not None
            and (self.now_s - self.last_departure_s) <= self.warm_ttl_s
        )

    def process(
        self,
        cfg_signature: Tuple[int, int, int],
        c_eff: float,
        requests: List[Request],
    ) -> StepResult:
        """处理一个窗口内的全部请求。

        冷启动判定：
          - 配置切换（签名变）→ 实例重建，窗口第一个请求 cold
          - TTL 过期 / 无实例 → 第一个请求 cold
        冷启动阻塞（simfaas 语义）：cold_end 前到达的请求等待
        max(arrival, cold_end) 后才开始 warm service。
        """
        res = StepResult()
        if not requests:
            self.last_departure_s = self.now_s
            return res

        reqs = sorted(requests, key=lambda r: r.arrival_ms)
        rebuild = cfg_signature != self.config_signature
        cold_first = rebuild or (not self._warm())
        if rebuild:
            self.config_signature = cfg_signature

        slots_n = max(int(round(c_eff)), 1)
        slot_free = [0.0] * slots_n  # 每槽最早空闲时刻（ms，相对窗口起点）
        cold_end_ms: Optional[float] = None
        first_arr = reqs[0].arrival_ms

        for i, req in enumerate(reqs):
            cold = cold_first and i == 0
            if cold:
                cold_end_ms = first_arr + req.init_ms
            slot = min(range(slots_n), key=lambda k: slot_free[k])
            # 开始时刻：到达后槽空闲；若 cold 进行中，须等 cold_end（simfaas）
            start = max(req.arrival_ms, slot_free[slot])
            if cold_end_ms is not None and req.arrival_ms < cold_end_ms:
                start = max(start, cold_end_ms)
            completion = start + req.service_ms
            latency = completion - req.arrival_ms
            ok = latency <= req.timeout_ms
            res.n_req += 1
            res.n_cold += int(cold)
            res.n_fail += int(not ok)
            res.latencies_ms.append(latency)
            res.billed_ms.append(min(latency, req.timeout_ms))
            slot_free[slot] = completion

        # 最后完成时刻用于 TTL（termination = last_departure + threshold）
        self.last_departure_s = self.now_s + max(slot_free) / 1000.0
        return res

    def advance(self, dt_s: float) -> None:
        self.now_s += dt_s
