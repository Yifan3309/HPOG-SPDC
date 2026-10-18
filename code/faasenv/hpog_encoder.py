"""HPOG 静态特征编码 —— Try-1 state 的 static 通道。

子集 A（`ablate_hpog_steps.py` 结论，删冗余的 `libs`）：
    scalar(3) + ops(16) + scale(5) + inter(7) = **31 维**
来自 `code/features.py`：**离线源码解析、零探测、决策时可见**（方向决策 #6）。
函数 → 源码 (path, entry) 取自 `dataset/labels.json`。

设计要点（修方法论）：
  - 进 state 的是**代码结构**，不是仿真器 service-model 真值（后者是答案泄漏）。
  - `n` 只通过显式 operating-point 通道进入（本模块只用其构造 `+log n` 交互，符合"决策时可见"）。
"""
import json
import os
import sys

import numpy as np

_CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # code/
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)
import features as _F  # noqa: E402


def _root() -> str:
    return os.path.dirname(_CODE)


def _subset_cols():
    """features.vector 布局：scalar(3)+ops(O)+libs(L)+scale(5)+inter(rest)。"""
    o, l = len(_F.OPS), len(_F.LIBS)
    a = 3
    b = a + o
    c = b + l
    d = c + 5
    scalar = list(range(0, 3))
    ops = list(range(a, b))
    scale = list(range(c, d))
    inter = list(range(d, 45))
    return scalar + ops + scale + inter


_COLS = _subset_cols()
STATIC_DIM = len(_COLS)                       # 31
_PATH_MAP = None
_DIGEST_CACHE = {}


def _paths():
    global _PATH_MAP
    if _PATH_MAP is None:
        p = os.path.join(_root(), "dataset", "labels.json")
        m = {}
        for r in json.load(open(p)):
            m[r["name"]] = (r["path"], r.get("entry", "main"))
        _PATH_MAP = m
    return _PATH_MAP


def _src_file(path):
    if os.path.isdir(path):
        py = [f for f in sorted(os.listdir(path)) if f.endswith(".py") and not f.startswith("__")]
        return os.path.join(path, py[0]) if py else None
    return path


def _digest(name):
    if name in _DIGEST_CACHE:
        return _DIGEST_CACHE[name]
    d = None
    ent = "main"
    rec = _paths().get(name)
    if rec:
        path, ent = rec
        p = path if os.path.isabs(path) else os.path.join(_root(), path)
        p = _src_file(p)
        if p and os.path.exists(p):
            try:
                d = _F.digest_of(p, ent)
            except Exception:
                d = None
    _DIGEST_CACHE[name] = d
    return d


def hpog_static_raw(name, n) -> np.ndarray:
    """未归一化的 31 维 static 向量；无源码/解析失败时返回全零（不崩）。"""
    d = _digest(name)
    if d is None:
        return np.zeros(STATIC_DIM, dtype=np.float32)
    v = _F.vector(d, n)
    return np.asarray([v[i] for i in _COLS], dtype=np.float32)


# 归一化统计量：只用**代码结构池**（labels.json 的函数 × 一组 n），不含任何性能标签 → 无泄漏。
# z-score 消除 HPOG 量纲（n_ops/交互项可达 ~20，远超 Box[-10,10]），否则 PPO 会不稳/崩溃。
_STATS = None
_N_GRID = (50, 200, 1000, 5000, 20000, 100000, 300000)


def _stats():
    global _STATS
    if _STATS is None:
        vecs = []
        for name in _paths():
            for n in _N_GRID:
                vecs.append(hpog_static_raw(name, n))
        A = np.asarray(vecs, dtype=np.float64)
        mean = A.mean(axis=0)
        std = A.std(axis=0)
        std[std < 1e-6] = 1.0
        _STATS = (mean.astype(np.float32), std.astype(np.float32))
    return _STATS


def hpog_static(name, n) -> np.ndarray:
    """归一化后的 31 维 static 向量（z-score + clip 到 Box 范围）。"""
    v = hpog_static_raw(name, n)
    m, s = _stats()
    z = (v - m) / s
    return np.clip(z, -10.0, 10.0).astype(np.float32)
