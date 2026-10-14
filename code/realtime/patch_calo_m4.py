#!/usr/bin/env python3
"""M4：给 CALO 加**工作点感知**（operating-point awareness）。

改 6 个文件
  1 workload_sources.py  WorkloadStep 加字段 operating_point_n
  2 dynamic_environment.py  __init__ 收 workload_ns；_sample_workload 里按窗口轮换 n
  3 service_model.py     公开方法加 n 参数；按 t(n)=t(n0)*(n/n0)^alpha 缩放（alpha 用我们的实测数据）
  4 environment.py       把 n 传给采样器 + 写进 state 的 context
  5 state_components.py  ConfigurationContext 加 operating_point_n + 1 维特征
  6 state_space.py       CONTEXT_DIM 27 -> 28
用法：python3 code/realtime/patch_calo_m4.py [--dry-run|--revert]
"""
import argparse, os, shutil, sys

CALO = os.path.expanduser("~/serverless/corpora/calo")
R = os.path.join(CALO, "rl_optimizer")
ALPHA = os.path.expanduser("~/serverless/analysis/resource/results/ops_alpha_corrected.preview.json")

P = {
 "ws": os.path.join(R, "workload_sources.py"),
 "de": os.path.join(R, "dynamic_environment.py"),
 "sm": os.path.join(R, "service_model.py"),
 "en": os.path.join(R, "environment.py"),
 "sc": os.path.join(R, "state_components.py"),
 "ss": os.path.join(R, "state_space.py"),
}

EDITS = {
 "ws": [(
   """    burstiness_hint: float = 1.0""",
   """    burstiness_hint: float = 1.0
    operating_point_n: float = 500.0     # [M4] 该窗口的输入规模（工作点）""")],

 "de": [(
   """        self.load_change_freq = max(1, int(load_change_freq))""",
   """        self.load_change_freq = max(1, int(load_change_freq))
        # [M4] 工作点序列：按负载窗口轮换（让策略必须 condition on n）
        import os as _os
        _ns = _os.environ.get("CALO_WORKLOAD_NS", "")
        self.workload_ns = [float(x) for x in _ns.split(",") if x.strip()] or [500.0]"""),
  (
   """        return self._workload_driver.next_step(source_index)""",
   """        step = self._workload_driver.next_step(source_index)
        # [M4] 把工作点绑到同一窗口上
        if hasattr(step, "operating_point_n"):
            try:
                step.operating_point_n = float(self.workload_ns[source_index % len(self.workload_ns)])
            except Exception:
                pass
        return step""")],

 "sm": [(
   """    def sample_warm_runtime_ms(
        self,
        benchmark: str,
        memory_mb: int,
        timeout_sec: int,
        architecture: str,
        arrival_rate_per_sec: float | None = None,
    ) -> float:
        \"\"\"Sample one warm runtime in milliseconds.\"\"\"""",
   """    # [M4] 工作点缩放：t(n) = t(n0) * (n/n0)^alpha（alpha 来自我们的实测增长指数）
    def _scale_n(self, value: float, benchmark: str, n: float | None) -> float:
        if not n or float(n) <= 0:
            return float(value)
        n0 = float(os.environ.get("CALO_CALIB_N0", "500"))
        a = _ALPHA.get(benchmark)
        if a is None:
            return float(value)
        return float(value * (float(n) / n0) ** float(a))

    def sample_warm_runtime_ms(
        self,
        benchmark: str,
        memory_mb: int,
        timeout_sec: int,
        architecture: str,
        arrival_rate_per_sec: float | None = None,
        n: float | None = None,
    ) -> float:
        \"\"\"Sample one warm runtime (M4: scaled by operating point).\"\"\"
        return self._scale_n(
            self._sample_warm_runtime_ms_base(
                benchmark, memory_mb, timeout_sec, architecture, arrival_rate_per_sec),
            benchmark, n)

    def _sample_warm_runtime_ms_base(
        self,
        benchmark: str,
        memory_mb: int,
        timeout_sec: int,
        architecture: str,
        arrival_rate_per_sec: float | None = None,
    ) -> float:
        \"\"\"Sample one warm runtime in milliseconds.\"\"\""""),
  (
   """    def sample_cold_overhead_ms(
        self,
        benchmark: str,
        memory_mb: int,
        timeout_sec: int,
        architecture: str,
        idle_gap_sec: float = 0.0,
    ) -> float:
        \"\"\"Sample one cold-start overhead in milliseconds.\"\"\"""",
   """    def sample_cold_overhead_ms(
        self,
        benchmark: str,
        memory_mb: int,
        timeout_sec: int,
        architecture: str,
        idle_gap_sec: float = 0.0,
        n: float | None = None,
    ) -> float:
        \"\"\"Sample one cold-start overhead (M4: scaled by operating point).\"\"\"
        return self._scale_n(
            self._sample_cold_overhead_ms_base(
                benchmark, memory_mb, timeout_sec, architecture, idle_gap_sec),
            benchmark, n)

    def _sample_cold_overhead_ms_base(
        self,
        benchmark: str,
        memory_mb: int,
        timeout_sec: int,
        architecture: str,
        idle_gap_sec: float = 0.0,
    ) -> float:
        \"\"\"Sample one cold-start overhead in milliseconds.\"\"\"""")],

 "en": [(
   """                    architecture=config.architecture,
                    arrival_rate_per_sec=arrival_rate_per_sec,
                )""",
   """                    architecture=config.architecture,
                    arrival_rate_per_sec=arrival_rate_per_sec,
                    n=getattr(self.current_workload, "operating_point_n", None),   # [M4]
                )"""),
  (
   """                    architecture=config.architecture,
                    idle_gap_sec=idle_gap_sec,
                )""",
   """                    architecture=config.architecture,
                    idle_gap_sec=idle_gap_sec,
                    n=getattr(self.current_workload, "operating_point_n", None),   # [M4]
                )"""),
  (
   """        workload = self.current_workload
        window_start_sec = self.simulation_clock.now()""",
   """        workload = self.current_workload
        # [M4] 把当前工作点写进 state 的 context（否则策略**看不到** n）
        try:
            self.state_space.config_context.operating_point_n = float(
                getattr(workload, "operating_point_n", 500.0))
        except Exception:
            pass
        window_start_sec = self.simulation_clock.now()""")],

 "sc": [(
   """        self.failed_invocations = 0""",
   """        self.failed_invocations = 0
        self.operating_point_n = 500.0       # [M4] 当前工作点（输入规模）"""),
  (
   """        features = np.zeros(27, dtype=np.float32)""",
   """        features = np.zeros(28, dtype=np.float32)   # [M4] +1 维工作点"""),
  (
   """        features[8 + timeout_index] = 1.0""",
   """        features[8 + timeout_index] = 1.0
        # [M4] 归一化 log10(n)（n=1 -> 0，n=1e5 -> 1）
        try:
            import math as _m
            features[27] = float(np.clip(
                _m.log10(max(float(self.operating_point_n), 1.0)) / 5.0, 0.0, 1.0))
        except Exception:
            features[27] = 0.0""")],

 "ss": [(
   """    CONTEXT_DIM = 27""",
   """    CONTEXT_DIM = 28          # [M4] 27 -> 28（+ 工作点）""")],
}

HEADER_SM = f'''
# [M4] 我们的实测增长指数 alpha（t ~ n^alpha），来源：{ALPHA}
import json as _json
try:
    with open({ALPHA!r}) as _f:
        _ALPHA = {{r["name"]: r.get("alpha_cpu") for r in _json.load(_f) if r.get("alpha_cpu")}}
except Exception:
    _ALPHA = {{}}
'''


def apply(dry=False):
    ok = True
    for key, path in P.items():
        if not os.path.exists(path):
            print(f"  [skip] {path}"); continue
        s = open(path, encoding="utf-8").read()
        if "[M4]" in s:
            print(f"  [ok]  {os.path.basename(path)} 已打过 M4"); continue
        edits = list(EDITS[key])
        if key == "sm":
            # 先在 import 段后插入 alpha 表
            anchor = "from .lightgbm_service_surrogate import LightGBMServiceSurrogate"
            if anchor not in s:
                print(f"  [FAIL] {path}: 找不到 alpha 插入锚点"); ok = False; continue
            edits = [(anchor, anchor + HEADER_SM)] + edits
            if not s.split("\n\n")[0].startswith("import os"):
                edits = [("from __future__ import annotations",
                          "from __future__ import annotations\nimport os")] + edits
        for old, new in edits:
            if old not in s:
                print(f"  [FAIL] {os.path.basename(path)} 锚点缺失: {old[:48]!r}")
                ok = False; break
            s = s.replace(old, new, 1)
        else:
            print(f"  [改]  {os.path.basename(path)}：{len(edits)} 处")
            if not dry:
                shutil.copy2(path, path + ".bak")
                open(path, "w", encoding="utf-8").write(s)
    print("\n" + ("完成（dry-run）" if dry else "完成") if ok else "\n有失败项")
    return 0 if ok else 1


def revert():
    for path in P.values():
        if os.path.exists(path + ".bak"):
            shutil.copy2(path + ".bak", path); print(f"已恢复 {path}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    sys.exit(revert() if a.revert else apply(a.dry_run))
