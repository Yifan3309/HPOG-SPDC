"""结构特征：源码 -> HPOG digest -> 固定长度特征向量。

复用 code/hpog 的 HPOG 构造器（纯标准库，无第三方依赖）。
"""
import ast
import math
import os
import sys

_HP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hpog")
if _HP not in sys.path:
    sys.path.insert(0, _HP)
import build_hpog as H  # noqa: E402

OPS = H.OP_TABLE["op_types"]
LIBS = H.OP_TABLE["libs"]
PARALLEL = {"GEMM", "CONV", "REDUCE", "FFT"}
PARALLEL_ORDER = sorted(PARALLEL)     # 固定顺序，避免特征列漂移


def hpog_of(path, entry="main"):
    tree = ast.parse(open(path, encoding="utf-8").read())
    aliases = H.build_aliases(tree)
    funcs = H.collect_functions(tree)
    if entry not in funcs:
        raise SystemExit(f"entry {entry!r} not found in {path}; has {sorted(funcs)}")
    hot = H.hot_path(entry, funcs, aliases)
    return H.Builder(funcs, aliases, hot).build(entry)


def digest_of(path, entry="main"):
    return H.digest(hpog_of(path, entry))


def vector(digest, n):
    """digest + 输入规模 -> 特征向量（V5：含规模、并行算子×规模交互）。"""
    logn = math.log10(max(n, 1))
    par = bool(set(digest["op_types"]) & PARALLEL)
    v = [digest["n_ops"], digest["n_loops"], digest["max_loop_depth"]]
    v += [digest["op_types"].get(o, 0) for o in OPS]
    v += [digest["libs"].get(l, 0) for l in LIBS]
    v += [logn, float(par) * logn]                                    # 规模 + 二值交互
    v += [digest["n_size_known"], digest["max_work_size_log"], digest["sum_work_size_log"]]
    v += [digest["op_types"].get(o, 0) * logn for o in PARALLEL_ORDER]   # 每个并行算子×规模
    v += [digest["max_loop_depth"] * logn, digest["n_loops"] * logn]    # 循环×规模
    v += [float(par and digest["n_size_known"] > 0)]                    # 并行且规模已知
    return v


def feature_names():
    names = ["n_ops", "n_loops", "max_loop_depth"]
    names += [f"op_{o}" for o in OPS]
    names += [f"lib_{l}" for l in LIBS]
    names += ["log_n", "parallel_x_log_n"]
    return names
