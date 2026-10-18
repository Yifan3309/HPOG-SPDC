"""仿真噪声模型（M1）——按**真机标定**注入，使"在线探测"有信息价值。

来源（可写进论文，非人为假设）：
  results/calib/calib_quality.json  同 session 重复噪声 noise_cv_* / 跨 session 漂移 xsess_*
  results/realtime/ow_mem_check.json  sub-core 份额不确定（配置相关，mem<512）

模型（乘性、LogNormal，服务时间正且右偏）：
    t_service = t_nominal · D_env · d_cfg · ε_req
    rss       = rss_nominal · N_rss
    init      = init_nominal · N_init
  - D_env : **共享环境漂移**，episode 内**分段常数、阶跃突变**（hazard），
            探任一档可揭示（信息模型：共享可见）。
  - d_cfg : 每 (episode, cfg) 隐变量（CPU 份额/sub-core 等），需**探该档**才能估计。
  - ε_req : 每请求 i.i.d.（不可约），探测需**平均**（k 次方差 ↓1/k）。
真值永不进 state；history/probe 只见带噪样本。
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_CQ = os.path.join(ROOT, "results", "calib", "calib_quality.json")
_OM = os.path.join(ROOT, "results", "realtime", "ow_mem_check.json")

# 无标定时或标定缺失的兜底（保守小噪声）
_DEFAULT = {"sig_req": 0.05, "sig_env": 0.07, "sig_cfg": 0.03, "sig_rss": 0.05, "sig_init": 0.10}
# 配置相关（sub-core，mem<512）的额外不确定（由 ow_mem_check 的 sub-core 偏差区间估计）
SIG_CFG_SUBCORE = 0.20
HAZARD = 0.05          # 每步环境阶跃概率（期望 ~3 次/64 步 episode）
MEM_SHARE_MB_PER_CORE = 512


def _load_cq():
    try:
        return json.load(open(_CQ)).get("functions", {})
    except Exception:
        return {}


_CQ = _load_cq()


def params_for(name: str, mode: str = "median") -> dict:
    """每函数噪声参数。mode ∈ {none, median, worst}。"""
    p = dict(_DEFAULT)
    f = _CQ.get(name)
    if f:
        key_r = "noise_cv_max" if mode == "worst" else "noise_cv_median"
        key_e = "xsess_max" if mode == "worst" else "xsess_median"
        if f.get(key_r) is not None:
            p["sig_req"] = float(f[key_r])
        if f.get(key_e) is not None:
            p["sig_env"] = float(f[key_e])
    return p


class DriftSchedule:
    """共享环境漂移 D_env：episode 内分段常数，随机断点处阶跃。"""

    def __init__(self, sig_env: float, hazard: float = HAZARD, rng=None):
        self.sig = float(sig_env)
        self.hazard = float(hazard)
        self.rng = rng or np.random.default_rng()
        self.log = float(self.rng.normal(0.0, self.sig)) if self.sig > 0 else 0.0

    def advance(self) -> float:
        if self.sig > 0 and self.rng.random() < self.hazard:
            self.log = float(self.rng.normal(0.0, self.sig))
        return math.exp(self.log)


class NoiseModel:
    """给定模式，产生每函数噪声分量。`none` 时全部为 1（可复现旧对照）。"""

    def __init__(self, mode: str = "median"):
        self.mode = mode
        self.enabled = mode != "none"

    def params(self, name: str) -> dict:
        return {"sig_req": 0.0, "sig_env": 0.0, "sig_cfg": 0.0,
                "sig_rss": 0.0, "sig_init": 0.0} if not self.enabled else params_for(name, self.mode)

    @staticmethod
    def sig_cfg(mem_mb: int, base: float) -> float:
        extra = SIG_CFG_SUBCORE if mem_mb < MEM_SHARE_MB_PER_CORE else 0.0
        return math.sqrt(base * base + extra * extra)
