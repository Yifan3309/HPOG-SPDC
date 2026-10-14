"""先验消融：量化"人工注入的结构知识"到底贡献了多少，并给出结构盲基线。

背景：`features.vector` 的强项可能全部来自 `op_table`（59 条"名字→算子"规则）+ 手工
PARALLEL={GEMM,CONV,REDUCE,FFT} 这一"哪些算子能并行"的先验。若如此，"structure-aware"
就名不副实。本脚本用**同一协议（留一函数法/Loo by function，124 样本/31 函数）**逐级
拆掉这些先验，看准确率掉多少；再用一个**结构盲**（只用源码 token 文本）的基线对照。

特征变体（同一分类器 GradientBoosting）：
  full            = V5（现状，含 op_table 算子类型 + 并行算子×规模交互）
  no_optypes      = 关掉 op_table 规则（所有调用→UNKNOWN），只留库/循环/规模
  no_parallel     = 保留算子类型，但删掉"并行算子×规模"交互与"并行且规模已知"这两类先验特征
  lib_only        = 只用库 + log n
  ast_shape       = 只用 n_ops/n_loops/loop_depth + log n（无算子、无库）
  text_bow        = **结构盲**：源码 token 词袋 + log n（这代表"不做结构建模"的下限）

跑（需 sklearn/numpy）：
  docker run --rm --network none -v <ROOT>:/work -w /work sc-probe:base \
      python code/eval/evaluate_priors.py
"""
import math
import os
import re
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # code/
import features  # noqa: E402


def load_samples():
    """读数据集制品，返回 [(name, path, entry, n, multi)]。

    自包含：直接读 dataset/labels.json（由 dataset/build.py 生成），
    不依赖任何外部项目。
    """
    import json as _json
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.environ.get("LABELS", os.path.join(here, "..", "..", "dataset", "labels.json"))
    rows = _json.load(open(p))
    return [(r["name"], r["path"], r["entry"], r.get("n", 1), r.get("multi")) for r in rows]

THRESH = 1.3
OPS = features.OPS
LIBS = features.LIBS
PARALLEL_ORDER = features.PARALLEL_ORDER
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


def _collapse_ops(d):
    """关掉 op_table 规则：所有算子归为 UNKNOWN，保留库/循环/规模。"""
    e = dict(d)
    e["op_types"] = {"UNKNOWN": d["n_ops"]}
    return e


def vec_full(d, n, _src=""):
    return features.vector(d, n)


def vec_no_optypes(d, n, _src=""):
    return features.vector(_collapse_ops(d), n)


def vec_no_parallel(d, n, _src=""):
    """删掉显式"并行算子"先验特征（op×log n 交互、parallel_x_log_n、parallel&known）。"""
    logn = math.log10(max(n, 1))
    v = [d["n_ops"], d["n_loops"], d["max_loop_depth"]]
    v += [d["op_types"].get(o, 0) for o in OPS]
    v += [d["libs"].get(l, 0) for l in LIBS]
    v += [logn]
    v += [d["n_size_known"], d["max_work_size_log"], d["sum_work_size_log"]]
    v += [d["max_loop_depth"] * logn, d["n_loops"] * logn]
    return v


def vec_lib_only(d, n, _src=""):
    return [math.log10(max(n, 1))] + [d["libs"].get(l, 0) for l in LIBS]


def vec_ast_shape(d, n, _src=""):
    return [d["n_ops"], d["n_loops"], d["max_loop_depth"], math.log10(max(n, 1))]


def vec_optype_size(d, n, _src=""):
    """只用"算子类型 + 规模"——即 op_table 的算子分类学，不含任何图/控制结构。"""
    return [d["op_types"].get(o, 0) for o in OPS] + [math.log10(max(n, 1))]


def vec_optype_lib_size(d, n, _src=""):
    return ([d["op_types"].get(o, 0) for o in OPS]
            + [d["libs"].get(l, 0) for l in LIBS] + [math.log10(max(n, 1))])


_VOCAB = {}


def build_vocab(srcs):
    toks = set()
    for s in srcs:
        toks |= {t.lower() for t in TOKEN_RE.findall(s)}
    for i, t in enumerate(sorted(toks)):
        _VOCAB[t] = i
    return len(_VOCAB)


def vec_text_bow(_d, n, src=""):
    v = [0.0] * (len(_VOCAB) + 1)
    for t in TOKEN_RE.findall(src):
        j = _VOCAB.get(t.lower())
        if j is not None:
            v[j] += 1.0
    v[-1] = math.log10(max(n, 1))
    return v


def loo(X, y, groups, clf_factory):
    pred = np.zeros_like(y)
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        if len(set(y[tr])) < 2:
            pred[te] = int(round(y[tr].mean()))
            continue
        sc = StandardScaler().fit(X[tr])
        clf = clf_factory().fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict(sc.transform(X[te]))
    return pred


def main():
    rows = load_samples()
    srcs = [open(p, encoding="utf-8", errors="ignore").read() for _, p, _, _, _ in rows]
    nvoc = build_vocab(srcs)
    print(f"样本 {len(rows)}  函数 {len(set(r[0] for r in rows))}  token 词表 {nvoc}")

    cache = {}
    for name, path, entry, n, multi in rows:
        if path not in cache:
            cache[path] = features.digest_of(path, entry)
    y = np.array([1 if m >= THRESH else 0 for _, _, _, _, m in rows])
    groups = np.array([r[0] for r in rows])

    variants = [
        ("full（现状 V5）", vec_full),
        ("no_optypes（关掉 op_table 规则）", vec_no_optypes),
        ("no_parallel（删并行算子先验特征）", vec_no_parallel),
        ("lib_only（只用库+规模）", vec_lib_only),
        ("ast_shape（只用控制结构+规模）", vec_ast_shape),
        ("optype_size（算子类型+规模，无图）", vec_optype_size),
        ("optype_lib_size（算子+库+规模）", vec_optype_lib_size),
        ("text_bow（结构盲：源码 token）", vec_text_bow),
    ]

    print(f"\n{'变体':34} {'维度':>5} {'GB acc':>8} {'LR acc':>8}  TP/FP/FN")
    res = {}
    for tag, fn in variants:
        X = np.array([fn(cache[p], n, s) for (_, p, _, n, _), s in zip(rows, srcs)], float)
        gb = loo(X, y, groups, lambda: GradientBoostingClassifier(random_state=0))
        lr = loo(X, y, groups,
                 lambda: LogisticRegression(max_iter=3000, class_weight="balanced"))
        gb_acc, lr_acc = (gb == y).mean(), (lr == y).mean()
        tp = int(((gb == 1) & (y == 1)).sum())
        fp = int(((gb == 1) & (y == 0)).sum())
        fn = int(((gb == 0) & (y == 1)).sum())
        res[tag] = {"dim": X.shape[1], "gb": float(gb_acc), "lr": float(lr_acc),
                    "tp": tp, "fp": fp, "fn": fn}
        print(f"{tag:34} {X.shape[1]:5} {gb_acc:8.3f} {lr_acc:8.3f}  {tp}/{fp}/{fn}")

    print(f"\n对照：Provider default = {(1 - y.mean()):.3f}（全猜不吃多核），多数类先验 = {max(y.mean(), 1 - y.mean()):.3f}")
    base = res["full（现状 V5）"]["gb"]
    print("\n相对 full 的先验贡献（GB）：")
    for tag, _ in variants[1:]:
        print(f"  {tag:34} Δacc = {res[tag]['gb'] - base:+.3f}")


if __name__ == "__main__":
    main()
