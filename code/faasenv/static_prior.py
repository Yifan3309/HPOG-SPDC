"""学习式静态先验 g(HPOG, n) → 粗粒度画像 + 预测方差（M2）。

方法（方向决策 §10）：静态先验预测**粗粒度画像**（服务时间量级 t1、多核加速 multi、
内存脚印 rss），而非直接 48 类；再由 `ServiceModel` 解析选 (core, mem, timeout)。
预测方差来自随机森林的**逐树离散度**，供 M3/M4 决定"何时探测"。

数据来源（性能真值**仅用于训练先验**）：
  - multi / rss : `dataset/labels.json`（179 函数，实测标签），特征用标签自带 n。
  - t1_ms       : `results/raw/opsweep.jsonl` 的 `op_kind=="n"` 行（14 函数多工作点）。
泛化：**留一函数**（LOO）；部署时把评估函数排除出训练集。
特征：`hpog_encoder.hpog_static`（31 维，零探测、源码解析）⊕ log(n)。
"""
import json
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)
try:
    from .hpog_encoder import hpog_static  # noqa: E402
except ImportError:  # 直接以脚本运行
    from hpog_encoder import hpog_static  # noqa: E402

OPSWEEP = os.path.join(ROOT, "results", "raw", "opsweep.jsonl")
LABELS = os.path.join(ROOT, "dataset", "labels.json")
SAFETY_MEM = 1.3          # mem 选择：预测 rss × 安全系数
MARGIN_TIMEOUT = 2.5      # timeout 选择：预测服务时间 × 裕度
TIMEOUTS = [60, 120, 300, 900]
MEMS = [128, 256, 512, 1024]
_T2A = {"log_t1": "t1_ms", "log_multi": "multi", "log_rss": "rss_mb"}


def _feature(name: str, n: float) -> np.ndarray:
    return np.concatenate([hpog_static(name, n), [math.log1p(max(n, 0.0))]]).astype(np.float64)


def load_class_rows() -> list:
    out = []
    for r in json.load(open(LABELS)):
        if r.get("multi") is None or r.get("rss_mb") is None:
            continue
        try:
            n = float(r["n"])
        except (TypeError, ValueError):
            n = 1.0
        out.append({"name": r["name"], "n": n,
                    "multi": float(r["multi"]), "rss_mb": float(r["rss_mb"])})
    return out


def load_time_rows() -> list:
    out = []
    for line in open(OPSWEEP):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("op_kind") != "n" or not r.get("t1_ms", 0) > 0:
            continue
        out.append({"name": r["name"], "n": float(r["op"]), "t1_ms": float(r["t1_ms"])})
    return out


def _rf():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)


def _tree_stats(rf, x):
    tree = np.array([est.predict(x)[0] for est in rf.estimators_])
    return float(tree.mean()), float(tree.std())


@dataclass
class Profile:
    t1_ms: float
    multi: float
    rss_mb: float
    std: dict          # log 空间逐目标 std（预测方差）

    def core_choice(self) -> int:
        if self.multi < 1.3:
            return 1
        return 2 if self.multi < 2.0 else 4

    def mem_choice(self) -> int:
        need = self.rss_mb * SAFETY_MEM
        for m in MEMS:
            if m >= need:
                return m
        return MEMS[-1]

    def timeout_choice(self, core: int) -> int:
        spd = 1.0 + max(0.0, self.multi - 1.0) * (core - 1) / 3.0
        need_s = self.t1_ms / max(spd, 1e-3) / 1000.0 * MARGIN_TIMEOUT
        for t in TIMEOUTS:
            if t >= need_s:
                return t
        return TIMEOUTS[-1]

    def config(self) -> tuple:
        core = self.core_choice()
        return core, self.mem_choice(), self.timeout_choice(core)


class StaticPrior:
    def __init__(self, models: dict, meta: dict = None):
        self.models = models
        self.meta = meta or {}
        self._cache = {}

    @classmethod
    def fit(cls, class_rows=None, time_rows=None, exclude=(), which=("log_t1", "log_multi", "log_rss")) -> "StaticPrior":
        excl = set(exclude)
        models = {}
        if "log_multi" in which or "log_rss" in which:
            cr = [r for r in (class_rows if class_rows is not None else load_class_rows())
                  if r["name"] not in excl]
            Xc = np.array([_feature(r["name"], r["n"]) for r in cr])
            if "log_multi" in which:
                models["log_multi"] = _rf().fit(Xc, [math.log(max(r["multi"], 1e-6)) for r in cr])
            if "log_rss" in which:
                models["log_rss"] = _rf().fit(Xc, [math.log(max(r["rss_mb"], 1e-6)) for r in cr])
        if "log_t1" in which:
            tr = [r for r in (time_rows if time_rows is not None else load_time_rows())
                  if r["name"] not in excl]
            Xt = np.array([_feature(r["name"], r["n"]) for r in tr])
            models["log_t1"] = _rf().fit(Xt, [math.log(max(r["t1_ms"], 1e-6)) for r in tr])
        return cls(models)

    def predict(self, name: str, n: float) -> Profile:
        key = (name, round(float(n), 3))
        if key in self._cache:
            return self._cache[key]
        x = _feature(name, n).reshape(1, -1)
        mean, std = {}, {}
        for t, rf in self.models.items():
            m, s = _tree_stats(rf, x)
            mean[t], std[t] = m, s
        exp = lambda k: math.exp(mean[k]) if k in mean else 1.0
        prof = Profile(t1_ms=exp("log_t1"), multi=exp("log_multi"), rss_mb=exp("log_rss"),
                       std={k: round(v, 4) for k, v in std.items()})
        self._cache[key] = prof
        return prof


def _loo_class(class_rows, time_rows, report_all=True) -> dict:
    funcs = sorted({r["name"] for r in class_rows})
    err = {t: [] for t in ("log_multi", "log_rss")}
    c_ok = m_ok = tot = 0
    for f in funcs:
        model = StaticPrior.fit(class_rows, time_rows, exclude=[f], which=("log_multi", "log_rss"))
        for r in class_rows:
            if r["name"] != f:
                continue
            p = model.predict(r["name"], r["n"])
            err["log_multi"].append(abs(math.log(max(p.multi, 1e-6)) - math.log(max(r["multi"], 1e-6))))
            err["log_rss"].append(abs(math.log(max(p.rss_mb, 1e-6)) - math.log(max(r["rss_mb"], 1e-6))))
            tot += 1
            c_ok += int((p.multi >= 1.3) == (r["multi"] >= 1.3))
            m_ok += int((p.rss_mb >= 128) == (r["rss_mb"] >= 128))
    return {"n_rows": tot, "n_funcs": len(funcs),
            "mae_log": {t: round(float(np.mean(v)), 4) for t, v in err.items()},
            "core_acc": round(c_ok / max(tot, 1), 4),
            "mem_acc": round(m_ok / max(tot, 1), 4)}


def _loo_time(time_rows) -> dict:
    funcs = sorted({r["name"] for r in time_rows})
    errs = []
    for f in funcs:
        model = StaticPrior.fit(exclude=[f], which=("log_t1",))
        for r in time_rows:
            if r["name"] != f:
                continue
            p = model.predict(r["name"], r["n"])
            errs.append(abs(math.log(max(p.t1_ms, 1e-6)) - math.log(max(r["t1_ms"], 1e-6))))
    return {"n_rows": len(errs), "n_funcs": len(funcs),
            "mae_log_t1": round(float(np.mean(errs)), 4)}


def loo_report() -> dict:
    cr, tr = load_class_rows(), load_time_rows()
    rep = {"class": _loo_class(cr, tr), "time": _loo_time(tr)}
    return rep


def main():
    cr, tr = load_class_rows(), load_time_rows()
    print(f"class rows {len(cr)} ({len({r['name'] for r in cr})} 函数) | "
          f"time rows {len(tr)} ({len({r['name'] for r in tr})} 函数)")
    rep = loo_report()
    print("LOO:", json.dumps(rep, ensure_ascii=False))
    od = os.path.join(ROOT, "results", "eval")
    os.makedirs(od, exist_ok=True)
    op = os.path.join(od, "static_prior.json")
    json.dump(rep, open(op, "w"), indent=1, ensure_ascii=False)
    print("写盘:", op)
    return 0


if __name__ == "__main__":
    sys.exit(main())
